"""Check the published inertial and contact curve at new times and across uninterrupted glides."""
import sys
import numpy as np
from runner_leg_contact import ROOT,WORK,OBS,write,read_json,digest,support
from runner_inertial_motion import athlete_com
from runner_image_review import PROJECT
from fit_transitions import bind,prepared
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry


def run(suffix='',version='programme_motion'):
    name=version+suffix;p=WORK/name;parent=WORK/('mounted_final'+suffix)
    with np.load(p/'modes.npz') as z:source=z['pts']/12800;cond=z['conditional_foot'];excluded=z['excluded']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:shots=z['shot_ids']
    fn=BladeTrajectory(p/'trajectory.npz');prior=read_json(ROOT/('mounted_final'+suffix+'_leg_check.json'))
    ref,cam,*_=bind(prepared,p/'source.json',p/'candidate.npz')
    stages=read_json(PROJECT/'events/ankara_2026/programmes/okada_mei_sp/action_timeline_1119.json')['phases']
    glide=np.zeros(len(source),bool)
    for ph in stages:
        if any(s in ph['action'] for s in ('滑','弓步','压步')):
            glide|=(source>=ph['first_seconds'])&(source<=ph['last_seconds'])
    hz=1600;ticks=np.arange(round(source[0]*hz),round(source[-1]*hz)+1)
    tall=[];gall=[];floor=0.;bound=0.;extreme=None
    for group in np.array_split(ticks,(len(ticks)+999)//1000):
        t=group/hz;w,active,inside=support(t,source,cond,shots,excluded)
        ok=(w>1-1e-8)&inside[:,None];iy=np.minimum(len(source)-1,group//32-ticks[0]//32)
        z=fn(t)['lowest_steel_m'][:,:,2]*100
        tall.extend(z[ok]);gall.extend(z[ok&glide[iy,None]])
        if active.any():floor=min(floor,float(z[active].min()))
        if ok.any():
            i,f=np.unravel_index(np.where(ok,abs(z),-1).argmax(),z.shape)
            if abs(z[i,f])>=bound:bound=abs(z[i,f]);extreme=[float(t[i]),int(f),float(z[i,f])]
    mass=ContinuousMassGeometry(ref);flights={}
    for key,win in read_json(ROOT/('programme_motion'+suffix+'_inertial.json'))['jumps'].items():
        a,b=win['source_in_air'];t=np.arange(round(a*400),round(b*400)+1)/400
        com=athlete_com(ref,mass,t-source[0]);u=t-t.mean();line=np.c_[np.ones(len(t)),u]
        err=com[:,:2]-line@np.linalg.lstsq(line,com[:,:2],rcond=None)[0]
        poly=np.polyfit(u,com[:,2],2);z=com[:,2]-np.polyval(poly,u)
        flights[key]=dict(flight_first_last_exposures=[a,b],horizontal_rms_mm=float(np.sqrt((err*err).sum(1).mean())*1000),
            max_horizontal_mm=float(np.linalg.norm(err,axis=1).max()*1000),vertical_acceleration_mps2=float(2*poly[0]),
            vertical_rms_mm=float(np.sqrt(np.mean(z*z))*1000))
    data=dict(prior,method=digest(__file__),candidate=digest(p/'candidate.npz'),samples_hz=hz,stance_count=len(tall),
        stance_signed_cm=np.percentile(tall,[0,5,50,95,100]).tolist(),stance_peak_frame=extreme,
        glide_signed_cm=np.percentile(gall,[0,5,50,95,100]).tolist(),all_steel_most_negative_cm=floor,flights=flights,
        support_hypothesis='Conditional foot and uninterrupted same-shot strata; exact-contact opening carries its separate verification.')
    write(ROOT/(name+'_leg_check.json'),data);print(name,extreme,flights,flush=True)
if __name__=='__main__':run(sys.argv[2] if len(sys.argv)>2 else '',sys.argv[1] if len(sys.argv)>1 else 'programme_motion')
