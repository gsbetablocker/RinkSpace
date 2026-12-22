"""Predict truly concealed intervals of the finished model from exterior poses on the original clock."""
import sys,numpy as np
from runner_image_review import ROOT,WORK,read_json,write,digest
from runner_covered_blade import exterior_curve
from runner_cold_test import reserve
from fit_transitions import bind,prepared
from source_joint_refit import save
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve,greville_times
from calibration.program_tracking.body_tracking.absolute_motion_state import curve_metadata,absolute_reference
from calibration.program_tracking.body_tracking.bone_axial_rotation import BoneAxialRotation
from runner_cold_scores import scores

def run(name,unseen=False):
    parent=WORK/name;dest=WORK/(name+('_unseen_cold' if unseen else '_cold'));dest.mkdir(exist_ok=True)
    ref,cam,_,doc,packet=bind(prepared,parent/'source.json',parent/'candidate.npz')
    if unseen:
        from runner_final_holdout import reserve_new
        pts,spans,held,guard=reserve_new()
        assert spans==read_json(ROOT/'unseen_body_protocol.json')['windows']
    else:pts,spans,held,guard=reserve()
    origin=pts[0]/12800
    original=ref.absolute_curve;knots=original.knots;clock=greville_times(knots)+origin
    rest=AbsoluteMotionCurve(knots,original.position_controls,original.rotation_controls,original.edge_reference_quaternion)
    cold=exterior_curve(rest,origin,spans)
    axial=original.axial_rotation;controls=axial.controls.copy();removed=np.zeros(len(controls),bool)
    for a,b in spans:
        use=(knots[:-4]+origin<=b+.12)&(knots[4:]+origin>=a-.12);removed|=use
        idx=np.flatnonzero(use);l=idx[0]-1;r=idx[-1]+1
        u=((clock[idx]-clock[l])/(clock[r]-clock[l]))[:,None,None]
        controls[idx]=controls[l]+u*(controls[r]-controls[l])
    q=AbsoluteMotionCurve(knots,cold.position_controls,cold.rotation_controls,cold.edge_reference_quaternion,
        BoneAxialRotation(axial.chains,axial.axes,controls))
    result=dict(held_ranges=spans,source_guard_exposures=int(guard.sum()),core_exposures=int(held.sum()),
        replaced_full_body_controls=int(removed.sum()),base=digest(parent/'candidate.npz'),method=digest(__file__),
        conditional_inputs='Original single-view camera/scale, global athlete and boot parameters, four programme-wide relative-mount controls, hand binding, exterior full-body trajectories; no interior body controls, optical boot/metal/foreground data or support equations used to predict these windows.')
    doc['exterior_only_final_evaluation']=result;write(dest/'source.json',doc)
    cold_packet={k:v for k,v in packet.items() if k not in ('detail_joints','detail_seconds','detail_vectors')}
    save(dest,'candidate.npz',cold_packet|curve_metadata(q),q,absolute_reference(ref,q),dict(held_prediction=result,mode=dest.name))
    with np.load(parent/'modes.npz') as z:m=dict(z)
    m['excluded']=guard;m['blind_core']=held
    np.savez_compressed(dest/'modes.npz',**m)
    scores(dest.name,spans);write(ROOT/(name+('_unseen_protocol.json' if unseen else '_reserved_protocol.json')),result)
if __name__=='__main__':run(sys.argv[1])
