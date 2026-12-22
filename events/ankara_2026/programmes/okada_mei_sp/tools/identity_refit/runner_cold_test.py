"""Freeze an additional continuous source holdout and predict from its exterior controls only."""
import numpy as np,torch,json
from scipy.ndimage import binary_dilation
from runner_assembly_fit import AssemblyFit,export_geometry
from runner_image_review import ROOT,WORK,OBS,read_json,write,digest
from joint_programme import T,array,blind_curve,strip,quat
from calibration.program_tracking.body_tracking.absolute_motion_state import curve_from_packet,absolute_reference
from opening_support import enforce
from source_joint_refit import POLICY
from joint_programme import log

def reserve():
    with np.load(OBS/'shoe_occlusion_source.npz') as z:pts=z['source_pts'];shot=z['shot_ids']
    t=pts/12800;old=read_json(WORK/'protocol.json')['test_s']+read_json(WORK/'named_method.json')['windows']+read_json(ROOT/'image_method.json')['additional_test']
    used=np.zeros(len(t),bool)
    for a,b in old:used|=(t>=a-.08)&(t<=b+.08)
    for r in read_json(ROOT/'raw_cards.json'):used|=abs(pts-r['pts'])<=round(.10*12800)
    windows=[]
    for s in np.unique(shot):
        ii=np.flatnonzero(shot==s);target=np.quantile(ii,.74)
        for size in [7,4,2]:
            choices=[k for k in ii[size+5:-size-5] if not used[k-size:k+size+1].any()]
            if choices:
                k=min(choices,key=lambda j:abs(j-target));windows.append([float(t[k-size]),float(t[k+size])]);break
    for a,b in [(48.30,48.38),(49.66,49.72),(77.78,77.86),(117.34,117.40)]:
        if not used[(t>=a)&(t<=b)].any():windows.append([a,b])
    core=np.zeros(len(t),bool);guard=core.copy()
    for a,b in windows:
        core|=(t>=a-1e-7)&(t<=b+1e-7);guard|=(t>=a-.100001)&(t<=b+.100001)
    return pts,windows,core,guard
class ColdFit(AssemblyFit):
    audit_suffix='_cold'
    def source_data(self):
        pts,ranges,core,guard=reserve();assert np.array_equal(pts,self.pts)
        self.held=core;self.hidden=guard;self.train=~guard
        self.attach=T(strip(array(self.attach),guard));self.palm=T(strip(array(self.palm),guard))
        super().source_data()
    def __init__(self):
        pts,ranges,core,guard=reserve()
        super().__init__('delivery')
        self.out=WORK/'assembly_cold';self.out.mkdir(exist_ok=True);self.mode='assembly_cold'
        # Regenerate every current pose control with intersecting temporal support. The camera,
        # globally shared shoe/hand geometry and surrounding poses remain conditional inputs.
        with np.load(WORK/'assembly_delivery/candidate.npz') as z:full=curve_from_packet(z)
        clean=blind_curve(full,self.t[0],ranges)
        self.curve=clean;self.ref=absolute_reference(self.ref,clean)
        self.p=T(clean.position_controls);self.q=T(quat(clean.rotation_controls));self.chart=T(clean.edge_reference_quaternion)
        with torch.no_grad():self.delta.zero_()
        idx=array(self.idx);variable=np.zeros(len(self.p),bool);variable[np.unique(idx[binary_dilation(guard,iterations=7)])]=True
        self.mask=self.mask*T(variable[:,None,None]);self.exact_refresh()
        assert not array(self.use)[guard].any() and not self.fixed[guard].any() and not array(self.visible_mapped)[guard].any()
        assert not array(self.explicit_w)[guard].any() and not np.isin(self.yix,np.flatnonzero(guard)).any()
        for term in [self.ouse,self.line_use,self.cw,self.arc_ok,self.fgactive,self.grip,self.positive]:
            assert not array(term)[guard].any()
        self.doc['fresh_blind_protocol']=dict(ranges=ranges,guard_s=.1,source_controls_reset=True,whole_conditional_model=digest(WORK/'assembly_delivery/candidate.npz'),
            interpretation='All body, boot, runner, foreground, grip and source contact labels removed from guard before fitting. Same single-camera calibration, shared shape, relative global boot mount and surrounding reconstructed motion.')
        write(ROOT/'cold_method.json',self.doc['fresh_blind_protocol'])
if __name__=='__main__':
    fit=ColdFit();fit.run(100);export_geometry(fit)
