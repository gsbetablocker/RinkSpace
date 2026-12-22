"""Frozen ablation: restore only visible head, arms, pelvis and knees to a completely blacked-out clip."""
from pathlib import Path
import json,numpy as np
from joint_evidence import WORK,OBS,digest,write
from joint_programme import JointFit,T,array
from joint_workflow import verify_frozen
from joint_validation import evaluate

class VisibleProximal(JointFit):
    def source_data(self):
        super().source_data()
        with np.load(OBS/'body_track_source.npz') as z:
            order=z['model_joint_ids'].argsort(1)
            target=np.take_along_axis(z['uv'],order[:,:,None],1)
            seen=np.take_along_axis(z['use'],order,1)&np.isfinite(target).all(-1)
        allowed=self.hidden[:,None]&seen;allowed[:,15:]=False
        y=array(self.target).copy();mask=array(self.use).copy();y[allowed]=target[allowed];mask[allowed]=1
        self.target=T(y);self.use=T(mask)
        assert not mask[self.hidden,15:].any()
        for material in [self.ouse,self.cw,self.line_use,self.arc_ok]:
            assert not array(material)[self.hidden].any()
        self.obs_count['restored_visible_proximal_points']=int(allowed.sum())

def main():
    steps=verify_frozen();name='body_visible';target=WORK/name;target.mkdir(exist_ok=True)
    record=dict(parent=WORK.joinpath('freeze.json').name,sha256=digest(WORK/'freeze.json'),
        masks='Restore only COCO indices 0..14 throughout test and guard in the final frozen fit. Both ankles, both shoes, cuffs, blades, foreground and contact labels remain withheld. Identical cold first-stage initialization, surface correspondences and optimizer settings to the completely blind second stage.',
        original_test_seen=True,used_to_retune_frozen_objective=False,script_sha256=digest(__file__))
    protocol=target/'test.json'
    if protocol.exists():assert json.loads(protocol.read_text('utf8'))==record
    else:write(protocol,record)
    fit=VisibleProximal('blind');fit.mode=name;fit.out=target;fit.run(steps)
    del fit
    evaluate(name,'held')
if __name__=='__main__':main()
