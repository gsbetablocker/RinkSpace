"""Estimate the common rear blade extension using outsole-relative source measurements."""
from dataclasses import asdict,replace
import json
import numpy as np
from scipy.optimize import minimize_scalar
from runner_image_review import ROOT,WORK,read_json,write
from fit_transitions import bind,prepared
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from calibration.program_tracking.body_tracking.skate_template import profile_height
from motion_overlay import moving_projection

def run():
    par=WORK/'runner_delivery';ref,cam,*_=bind(prepared,par/'source.json',par/'candidate.npz')
    rows=read_json(ROOT/'shoe_tail_readings.json');ii=np.array([np.searchsorted(ref.p['pts'],r['pts']) for r in rows])
    f=np.array([r['foot'] for r in rows]);idx=np.arange(len(ii))
    times=ref.times[ii,None]+cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)
    st=fk_state(ref,ref.at(times.ravel()),np.zeros((times.size,69)))
    O=st['O'].reshape(len(ii),5,2,3)[idx,:,f];R=st['R'].reshape(len(ii),5,2,3,3)[idx,:,f]
    bindp=ref.binding.packet();p=bindp['parameters'];mesh=bindp['template']
    shell=np.asarray(mesh['vertices'])[np.unique(mesh['faces'][mesh['face_parts']=='outsole'])]
    raw=np.array([r['uv'] for r in rows]);u=raw[:,1]-raw[:,0];span=np.linalg.norm(u,axis=-1);u/=span[:,None]
    def project(q):
        world=O[:,:,None]+np.einsum('nkij,vj->nkvi',R,q)
        return moving_projection(cam,world,ii)['uv']
    ext=project(shell);img=(ext*u[:,None]).sum(-1);h=img.max(1);sim=img.max(1)-img.min(1)
    observed=((raw[:,2]-raw[:,1])*u).sum(-1)/span
    init=p.runner_rear_extension_m*ref.binding.ratio
    def predicted(metres):
        ext=metres/ref.binding.ratio;new=replace(p,runner_rear_extension_m=ext)
        q=np.array([[-ext,0,float(profile_height(np.array([-ext]),new)[0])]])
        return ((project(q)[:,0]*u).sum(-1)-h)/sim
    def fit(mask):
        def error(v):
            delta=(predicted(v)-observed)[mask]
            return (np.sqrt(1+(delta/.02)**2)-1).mean()
        return minimize_scalar(error,bounds=(.002,.19*p.sole_length_m*ref.binding.ratio),method='bounded').x
    mask=np.ones(len(ii),bool);revised=float(fit(mask));loo=[float(fit(mask&(idx!=i))) for i in idx]
    # The packet applies the fixed shape exponent to the base parameter separately.
    base=asdict(ref.binding.base_parameters);base['runner_rear_extension_m']*=revised/init
    out=dict(effective_previous_m=init,effective_revised_m=revised,leave_one_exposure_out_m=loo,base=base,
        ratio_observed=observed.tolist(),ratio_previous=predicted(init).tolist(),ratio_revised=predicted(revised).tolist(),
        observations=rows,assumption='Same rear extension for both skates. Uses a projected relative length from five source exposures and the existing single-view shoe size. Not a measured equipment specification.')
    write(ROOT/'shared_geometry.json',out);print(init,revised,loo,observed,predicted(revised),flush=True)
if __name__=='__main__':run()
