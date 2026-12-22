"""Reconstruct the concealed steel from original boot toe, heel, collar and body only."""
import numpy as np,torch
from runner_covered_blade import Covered
from runner_assembly_fit import WORK,ROOT,read_json,digest,T,array,quat,absolute_reference,curve_from_packet,mean_where,robust,export_geometry
from joint_named_refit import LEDGER,FEATURES
from joint_programme import I
class BootCondition(Covered):
    def __init__(self,bounded=False):
        super().__init__()
        self.bounded=bounded
        self.mode='boot_checked' if bounded else 'boot_condition';self.out=WORK/self.mode;self.out.mkdir(exist_ok=True)
        parent=WORK/'covered_steel'
        with np.load(parent/'candidate.npz') as z:self.curve=curve_from_packet(z)
        self.ref=absolute_reference(self.ref,self.curve);self.ref.binding.reference=self.ref
        self.p=T(self.curve.position_controls);self.q=T(quat(self.curve.rotation_controls));self.chart=T(self.curve.edge_reference_quaternion)
        with torch.no_grad():self.delta.zero_()
        self.exact_refresh()
        if bounded:
            with torch.no_grad():
                self.boot_prior=torch.cat([self.material_uv(slice(i,min(self.n,i+128))).detach() for i in range(0,self.n,128)])
        self.handmarks=[]
        for row in read_json(LEDGER)['samples']:
            if row['role']!='fit' or row['feature'] not in ('toe','heel','heel_block_rear','cuff_center','sole_middle'):continue
            i=np.searchsorted(self.pts,row['pts'])
            if not self.hidden[i] or row.get('source_kind') not in ('assistant_native_source_review','adjacent_source_flow','assistant_whole_boot_extent_region','assistant_visible_boot_region'):continue
            box=np.array(row.get('pixel_box',[row['uv'],row['uv']]));feature=FEATURES.index(row['feature'])
            if bounded:
                # The camera-side foot identifier can be ambiguous across crossing legs. Only
                # update from unambiguous, localized source material on an identified boot.
                if len(row.get('foot_candidates',[row['foot']]))!=1 or np.max(box[1]-box[0])>28:continue
                v=array(self.boot_prior[i,row['foot'],feature])
                if np.linalg.norm(v-np.clip(v,*box))>20:continue
            self.handmarks.append((i,row['foot'],feature,*box))
        if bounded:
            enable=np.zeros_like(array(self.mask));idx=array(self.idx)
            for i,foot,*_ in self.handmarks:enable[idx[i],8+int(foot)]=1.
            self.mask=self.mask*T(enable)
        self.table={}
        self.doc['visible_boot_only']=dict(source=digest(LEDGER),boot_rows=len(self.handmarks),prior=digest(parent/'candidate.npz'),retained_features=['upper shoe collar','boot heel','boot toe','heel block','midsole','visible original body'],withheld='runner, toe pick, mount image response, full shoe silhouette, source support labels and lower global foreground')
    def loss(self,a,b):
        if self.bounded:
            uv=self.material_uv(slice(a,b));use=T(self.hidden[a:b,None,None])
            d=uv-self.boot_prior[a:b]
            parts={'previous_continuous_pose':mean_where(d.square().sum(-1),use.expand(*d.shape[:-1]))*1.8}
        else:
            parts=super().loss(a,b)
        if (a,b) not in self.table:
            rows=[r for r in self.handmarks if a<=r[0]<b]
            self.table[a,b]=None if not rows else (I([r[0]-a for r in rows]),I([r[1] for r in rows]),I([r[2] for r in rows]),T([r[3] for r in rows]),T([r[4] for r in rows]))
        row=self.table[a,b]
        if row is not None:
            i,f,k,lo,hi=row;uv=self.material_uv(slice(a,b))[i,f,k];diff=uv-torch.maximum(lo,torch.minimum(hi,uv))
            if self.bounded:
                d=diff.square().sum(-1)
                parts['visible_boot_landmarks_in_gap']=(d/(1+d/100)).mean()
            else:
                parts['visible_boot_landmarks_in_gap']=robust(diff,4).sum(-1).mean()*7.
        return parts
if __name__=='__main__':
    import sys
    bounded='--bounded' in sys.argv
    fit=BootCondition(bounded);fit.run(75 if bounded else 130);export_geometry(fit)
