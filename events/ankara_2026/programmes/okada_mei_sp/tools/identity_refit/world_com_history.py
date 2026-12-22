"""Trace the actual rendered COM and the source of its frame-scale curvature through saved solves."""
import numpy as np
from runner_image_review import ROOT,WORK,write,digest
from runner_inertial_motion import athlete_com
from fit_transitions import bind,prepared
from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry

def percent(x):return np.percentile(x,[50,95,99,100]).tolist()
def run():
    stages=['named_delivery','assembly_delivery','material_native','material_paired','material_shell','skating_observed','visible_motion','material_guided','skating_guided','optical_skates','source_selected','mounted_final','programme_motion','reviewed_motion','skater_motion']
    out={};paths={}
    for name in stages:
        p=WORK/name
        if not (p/'candidate.npz').exists():continue
        ref,cam,*_=bind(prepared,p/'source.json',p/'candidate.npz')
        mass=ContinuousMassGeometry(ref)
        c=np.concatenate([athlete_com(ref,mass,s) for s in np.array_split(ref.times,44)])
        P=ref.absolute_curve.basis_sparse(ref.times)@ref.absolute_curve.position_controls*ref.binding.ratio
        v=np.diff(c,axis=0)*50;a=np.diff(c,n=2,axis=0)*2500;ar=np.diff(P,n=2,axis=0)*2500
        norm=lambda x:np.linalg.norm(x,axis=-1)
        eye=cam.midpoint['values'][1:-1,13:16]*cam.scale*ref.binding.ratio
        ray=(c[1:-1]-eye)[:,:2];ray/=norm(ray)[:,None]
        same=(cam.shot_ids[1:]==cam.shot_ids[:-1]);i=int(np.argmax(norm(v)));pts=ref.p['pts']
        out[name]=dict(hash=digest(p/'candidate.npz'),v=percent(norm(v)),a_xy=percent(norm(a[:,:2])),a_z=percent(abs(a[:,2])),
            a_root_xy=percent(norm(ar[:,:2])),a_articulation_xy=percent(norm((a-ar)[:,:2])),
            same_shot_a_xy=percent(norm(a[same[:-1]&same[1:],:2])),a_along_camera=percent(abs((a[:,:2]*ray).sum(1))),
            a_across_camera=percent(abs(a[:,0]*ray[:,1]-a[:,1]*ray[:,0])),max_speed_source=pts[i:i+2].tolist(),
            max_speed_same_shot=bool(same[i]))
        if name=='skater_motion':
            with np.load(p/'result.npz') as z:out[name]['max_saved_fresh_com_m']=float(abs(c-z['com_world_mid']).max())
        print(name,'a95',round(out[name]['a_xy'][1],2),'vmax',round(out[name]['v'][-1],2),flush=True)
        paths[name]=c;write(ROOT/'world_com_history.json',out)
    np.savez_compressed(ROOT/'world_com_history.npz',pts=pts,**paths)
if __name__=='__main__':run()
