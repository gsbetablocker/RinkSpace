"""Conditional jump measures, retaining both the state ambiguity and the 50 Hz exposure brackets."""
import numpy as np,json,sys
from joint_evidence import WORK,write
from joint_delivery import FINAL
from joint_validation import JUMPS
from fit_transitions import bind,prepared
from calibration.program_tracking.body_tracking.absolute_motion_state import curve_from_packet,absolute_reference
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve
from calibration.program_tracking.body_tracking.skate_physics import fk_state,batch_features
from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry

def run(mode='delivery'):
    model=WORK/mode;tag='' if mode=='delivery' else '_'+mode
    ref,*_=bind(prepared,model/'source.json',model/'candidate.npz')
    with np.load(model/'candidate.npz') as z:base=curve_from_packet(z)
    mass=ContinuousMassGeometry(ref);clock=ref.p['pts']/12800
    with np.load(WORK/('support_branches'+tag+'.npz')) as z:conditional=z['states'];branch_heights=z['lowest_cm']
    with np.load(model/'modes.npz') as z:native=z['contact'].argmax(1)
    stance_limit=json.loads((WORK/(mode+'_whole.json')).read_text('utf8'))['stance_height_cm']['p95']
    spans=json.loads((WORK/('support_branches'+tag+'.json')).read_text('utf8'))['intervals'];closure=[]
    for span in spans:
        inside=(clock>=span['first_s']-1e-7)&(clock<=span['last_s']+1e-7);rows=[]
        for state,altitude in zip(conditional,branch_heights):
            feet=np.array([[0,0],[1,0],[0,1],[1,1]],bool)[state[inside]]
            gap=abs(altitude[inside][feet])
            rows.append(dict(assumed_support_foot_exposures=len(gap),within_normal_stance_residual=int((gap<=stance_limit).sum()),
                max_support_gap_cm=float(gap.max()) if len(gap) else None,largest_penetration_cm=float(np.maximum(0,-altitude[inside]).max())))
        closure.append(dict(start=span['first_s'],end=span['last_s'],branches=rows))
    write(WORK/('branch_feasibility'+tag+'.json'),dict(reference_cm=stance_limit,intervals=closure))
    results={name:[] for name,a,b in JUMPS}
    for j,state in enumerate(np.vstack([native,conditional])):
        curve=base
        if j:
            with np.load(model/f'branch_{j}_body_controls.npz') as z:
                p=base.position_controls.copy();r=base.rotation_controls.copy();ids=z['control_ids'];p[ids]=z['position'];r[ids]=z['rotation']
                curve=AbsoluteMotionCurve(base.knots,p,r,base.edge_reference_quaternion)
        fit=absolute_reference(ref,curve)
        for name,a,b in JUMPS:
            i=np.abs(clock-(a+b)*.5).argmin()
            if state[i]!=0:results[name].append(dict(branch=j,reason='flight interior not airborne in conditioned path'));continue
            left=i;right=i
            while left and state[left-1]==0:left-=1
            while right<len(clock)-1 and state[right+1]==0:right+=1
            if left==0 or right>=len(clock)-1 or clock[right]-clock[left]>1.4:
                results[name].append(dict(branch=j,reason='no bounded contiguous airborne episode'));continue
            start=clock[[left-1,left]];end=clock[[right,right+1]]
            time=np.arange(round(start[0]*400),round(end[1]*400)+1)/400
            pose=fk_state(fit,fit.at(time-clock[0]),np.zeros((len(time),69)))
            com=mass.com(mass.from_pose(pose)[0])
            features=batch_features(fit.binding,pose['R'][[0,-1]],pose['O'][[0,-1]])
            steel=np.isin(features['semantics'],['runner','toe_pick'])
            height=features['height'][:,:,steel].min(2)*100
            supports=np.array([[0,0],[1,0],[0,1],[1,1]],bool)[state[[left-1,right+1]]]
            boundary_gap=[float(max(abs(h[m]))) for h,m in zip(height,supports)]
            vals=[]
            for l in np.flatnonzero(time<=start[1]+1e-9):
                for r in np.flatnonzero(time>=end[0]-1e-9):
                    vals.append([time[r]-time[l],(com[l:r+1,2].max()-com[l,2])*100,np.linalg.norm(com[r,:2]-com[l,:2])])
            stats=np.array(vals)
            results[name].append(dict(branch=j,start=start.tolist(),end=end.tolist(),last_support_and_first_contact_abs_steel_cm=boundary_gap,
                meets_stance_residual_scale=bool(max(boundary_gap)<=stance_limit),flight_s=[float(stats[:,0].min()),float(stats[:,0].max())],
                height_cm=[float(stats[:,1].min()),float(stats[:,1].max())],distance_m=[float(stats[:,2].min()),float(stats[:,2].max())]))
    write(WORK/('conditional_jumps'+tag+'.json'),dict(empirical_contact_residual_reference_cm=stance_limit,method='Discrete air/support paths give adjacent source-exposure brackets. Report the actual steel altitude of the classified supporting foot at both ends, compared with the 95th percentile in independently reviewed stances. COM height above takeoff and horizontal displacement are evaluated at 400 Hz. Model sensitivity only.',jumps=results))
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'delivery')
