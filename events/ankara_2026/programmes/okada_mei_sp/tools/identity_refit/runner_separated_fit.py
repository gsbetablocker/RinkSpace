"""Refit native 3D poses to exterior runner strips distinct from the visible dark outsole."""
import numpy as np,torch
from scipy.ndimage import binary_dilation
from runner_direction_fit import DirectionFit
from runner_assembly_fit import T,array,quat,absolute_reference,curve_from_packet,export_geometry,WORK,ROOT,mean_where,robust,digest
from runner_image_review import read_json
class ExteriorFit(DirectionFit):
    def __init__(self):
        super().__init__('delivery')
        self.mode='material_separated';self.out=WORK/self.mode;self.out.mkdir(exist_ok=True)
        base=WORK/'skating_delivery'
        with np.load(base/'candidate.npz') as z:self.curve=curve_from_packet(z)
        self.ref=absolute_reference(self.ref,self.curve);self.ref.binding.reference=self.ref
        self.p=T(self.curve.position_controls);self.q=T(quat(self.curve.rotation_controls));self.chart=T(self.curve.edge_reference_quaternion)
        with torch.no_grad():self.delta.zero_()
        self.exact_refresh()
        with np.load(ROOT/'separated_steel.npz') as z:observed=z['rail'];valid=z['use']
        # Some of the darkest outsole edges can be traced as "steel" by a single-band detector.
        # Prefer a continuous material strip underneath the mounted shoe when both are visible.
        with np.load(ROOT/'wide_fit.npz') as z:
            diff=np.linalg.norm((observed-z['rail']).mean(2),axis=-1)
            length=np.linalg.norm(z['rail'][:,:,-1]-z['rail'][:,:,0],axis=-1)
        disagree=valid&(diff>np.maximum(2.5,.045*length))
        self.valid_outer=T(valid);self.outer=T(np.nan_to_num(observed))
        self.mapped=torch.where(self.valid_outer[:,:,None,None].bool(),self.outer,self.mapped)
        self.band_use*=T(~disagree);self.line_use*=T(~disagree[:,:,None])
        # Retain the original directly read material and Boot/cuff/body factors throughout.
        controls=np.zeros(len(self.p),bool)
        controls[np.unique(array(self.idx)[binary_dilation(valid.any(1),iterations=5)])]=True
        self.mask*=T(controls[:,None,None])
        with np.load(base/'modes.npz') as z:self.floor_fixed=T(z['conditional_foot'])
        self.doc['exterior_steel']=dict(method=digest(__file__),source=digest(ROOT/'separated_steel.npz'),native_parent=digest(base/'candidate.npz'),
            two_band_observations=int(valid.sum()),competing_single_band=int(disagree.sum()),role='Outer supported reflective band and source upper/outsole stay on the same native boot FK. Preliminary 63.64–63.68 source readout served diagnosis; its 2D measurements were not inserted into the objective.')
    def loss(self,a,b):
        p=super().loss(a,b);sl=slice(a,b);s=self.state(sl);material=self.mounted(sl,s);rail=material[:,:,0];raw=self.outer[sl,:,1:-1]
        v=rail[:,:,1:]-rail[:,:,:-1];offset=raw[:,:,:,None]-rail[:,:,None,:-1]
        u=(offset*v[:,:,None]).sum(-1)/v.square().sum(-1)[:,:,None].clamp_min(.01)
        dist=(offset-u.clamp(0,1)[...,None]*v[:,:,None]).square().sum(-1).amin(-1)
        p['exterior_metal']=mean_where(8*(torch.sqrt(1+dist/4)-1),self.valid_outer[sl,:,None])*6.5
        # Pair the native near-side outsole with the exterior runner, keeping the visible
        # mounting gap when lean/pitch would otherwise project the steel on top of the boot.
        sole=material[:,:,2:4];normal=raw.mean(2)-self.sole_map[sl].mean(2);normal=normal/normal.norm(dim=-1,keepdim=True).clamp_min(.1)
        painted=(sole.mean(3)*normal[:,:,None]).sum(-1);near=painted.amax(2)
        sim=(rail[:,:,1:-1].mean(2)*normal).sum(-1)-near
        measured=((raw.mean(2)-self.sole_map[sl].mean(2))*normal).sum(-1)
        p['optical_mount_gap']=mean_where(robust(sim-measured,3),self.valid_outer[sl])*4.
        return p
if __name__=='__main__':
    fit=ExteriorFit();fit.run(150);export_geometry(fit)
