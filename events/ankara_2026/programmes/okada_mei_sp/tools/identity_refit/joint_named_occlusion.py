"""Evaluate the material-refined model when both shoes are hidden but body observations remain."""
import numpy as np,torch
from scipy.spatial.transform import Rotation
from joint_named_refit import NamedFit
from joint_programme import T,array
from joint_evidence import WORK,OBS
from joint_validation import evaluate
from calibration.program_tracking.body_tracking.absolute_motion_state import curve_from_packet

def run():
    fit=NamedFit('blind')
    with np.load(OBS/'body_track_source.npz') as z:
        order=z['model_joint_ids'].argsort(1);y=np.take_along_axis(z['uv'],order[:,:,None],1)
        ok=np.take_along_axis(z['use'],order,1)&np.isfinite(y).all(-1)
    valid=fit.hidden[:,None]&ok;valid[:,15:]=False
    target=array(fit.target).copy();active=array(fit.use).copy();target[valid]=y[valid];active[valid]=1
    fit.target=T(target);fit.use=T(active)
    assert not np.any(active[fit.hidden,15:]) and not np.any(fit.hidden[fit.yix])
    with np.load(WORK/'body_visible/candidate.npz') as z:start=curve_from_packet(z)
    d=np.concatenate([((start.position_controls-fit.curve.position_controls)/.15)[:,None],
        Rotation.from_matrix((fit.curve.rotation_controls.transpose(0,1,3,2)@start.rotation_controls).reshape(-1,3,3)).as_rotvec().reshape(len(fit.p),22,3)],1)
    with torch.no_grad():fit.delta.copy_(T(d))
    fit.mode='named_body_visible';fit.out=WORK/fit.mode;fit.out.mkdir(exist_ok=True);fit.run(100)
    del fit;evaluate('named_body_visible','held')
if __name__=='__main__':run()
