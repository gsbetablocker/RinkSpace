"""Fit one world translation for athlete and attached equipment across each conditional flight."""
import json
import shutil
import sys
import numpy as np
from scipy.linalg import block_diag
from runner_image_review import ROOT,WORK,OBS,read_json,write,digest
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference,curve_metadata
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from motion_overlay import moving_projection
from fit_transitions import bind,prepared
from source_joint_refit import save
from joint_validation import JUMPS


def athlete_com(ref,mass,t):
    fk=fk_state(ref,ref.at(t),np.zeros((len(t),69)))
    return mass.com(mass.from_pose(fk)[0])


def linear_world_residual(t,com):
    u=t-t.mean()
    target=com.copy();target[:,2]+=.5*9.80665*u*u
    line=np.c_[np.ones(len(u)),u]
    return target-line@np.linalg.lstsq(line,target,rcond=None)[0]


def run(suffix=''):
    parent=WORK/('mounted_final'+suffix);dest=WORK/('programme_motion'+suffix);dest.mkdir(exist_ok=True)
    ref,cam,_,doc,packet=bind(prepared,parent/'source.json',parent/'candidate.npz')
    curve=ref.absolute_curve;mass=ContinuousMassGeometry(ref);ratio=ref.binding.ratio
    with np.load(parent/'modes.npz') as z:pts=z['pts'];state=z['decision']
    source=pts/12800;origin=source[0];delta=np.zeros_like(curve.position_controls);records={}
    blades=BladeTrajectory(parent/'trajectory.npz')
    with np.load(OBS/'body_track_source.npz') as z:
        order=z['model_joint_ids'].argsort(axis=1)
        obs=np.take_along_axis(z['uv'],order[:,:,None],axis=1);valid=np.take_along_axis(z['use'],order,axis=1)
    with np.load(ROOT/'original_boot_envelopes.npz') as z:shoe=z['weight'].max(axis=2)
    for tag,left,right in JUMPS:
        k=np.argmin(abs(source-(left+right)*.5));lo=hi=k
        while lo>0 and state[lo-1]==0:lo-=1
        while hi<len(source)-1 and state[hi+1]==0:hi+=1
        if state[k]!=0:raise ValueError(tag)
        first,last=source[lo-1],source[hi+1]
        tt=np.arange(round((first-.32)*200),round((last+.32)*200)+1)/200
        B=curve.basis_sparse(tt-origin).toarray()
        support=(curve.knots[:-4]+origin>=tt[0]-1e-9)&(curve.knots[4:]+origin<=tt[-1]+1e-9)
        ids=np.flatnonzero(support);A=B[:,ids];m=len(ids);zallowed=(curve.knots[ids]+origin>first+1e-7)&(curve.knots[ids+4]+origin<last-1e-7)
        com=athlete_com(ref,mass,tt-origin)
        ii=np.flatnonzero((source>=tt[0])&(source<=tt[-1]))
        t5=ref.times[ii,None]+cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)
        fk=fk_state(ref,ref.at(t5.ravel()),np.zeros((t5.size,69)))
        gear=fk['O'][:,:,None]+np.einsum('nfij,vj->nfvi',fk['R'],np.vstack([blades.local_ends,ref.binding.packet()['upper'][np.unique(ref.binding.packet()['collar'])].mean(0)]))
        nodes=np.concatenate([ref.world(ref.at(t5.ravel()))['coco'],gear.reshape(t5.size,-1,3)],axis=1).reshape(len(ii),5,-1,3)
        pred=moving_projection(cam,nodes,ii,jacobian=True);uv=pred['uv'];jac=pred['pixel_jac_nodes'].sum(3)/ratio
        camera_weight=np.c_[np.where(valid[ii],1.,.2)*np.array([.18]*5+[1.2]*2+[.6]*4+[1.0]*2+[.75]*2+[.55]*2),
            np.repeat(.5+shoe[ii]*2.3,3,axis=1)]
        # Keep high-quality proximal joint observations and all visible mounted material.
        # A detector can place a swapped ankle tens of pixels away; that cue is bounded.
        err=np.where(valid[ii,:,None],obs[ii]-uv[:,:17],0.)
        err*=np.minimum(1,4./np.maximum(.01,np.linalg.norm(err,axis=-1)))[...,None]
        residual=np.concatenate([err*.36,np.zeros_like(uv[:,17:])],axis=1)
        E=curve.basis_sparse(ref.times[ii])[:,ids].toarray()
        # Unknowns are XYZ translations of the original native controls plus each
        # component's affine COM intercept and velocity. They all share source time.
        bl=[np.arange(m),np.arange(m),np.flatnonzero(zallowed)]
        offsets=np.cumsum([0]+[len(g) for g in bl]);d=int(offsets[-1]+6)
        rows=[];targets=[]
        M=np.zeros((*jac.shape[:3],d))
        for f,g in enumerate(bl):M[:,:,:,offsets[f]:offsets[f+1]]=jac[:,:,:,f,None]*E[:,None,None,g]
        w=np.sqrt(camera_weight/camera_weight.sum(1,keepdims=True))[...,None]
        rows.append((M*w[:,:,:,None]).reshape(-1,d));targets.append((residual*w).ravel())
        core=(tt>=source[lo]-1e-7)&(tt<=source[hi]+1e-7);u=tt[core]-tt[core].mean()
        # Use SI where gravity is known. The cubic native curve approximates the
        # internal motion at 200 Hz. Exact airborne endpoints remain conditional.
        physical=com[core]-com[core].mean(0);physical[:,2]+=.5*9.80665*u*u
        for f,g in enumerate(bl):
            C=np.zeros((len(u),d));C[:,offsets[f]:offsets[f+1]]=A[core][:,g]
            C[:,offsets[-1]+2*f:offsets[-1]+2*f+2]=-np.c_[np.ones(len(u)),u]
            scale=1800. if f<2 else 1300.
            rows.append(C*scale*.5);targets.append(-physical[:,f]*scale*.5)
            # Keep supported motion smooth on both sides. Penalize acceleration
            # of the total world COM, not accelerations of a correction in flight.
            outside=(tt[1:-1]<first)|(tt[1:-1]>last)
            C=np.zeros((outside.sum(),d));C[:,offsets[f]:offsets[f+1]]=np.diff(A,n=2,axis=0)[outside][:,g]
            rows.append(C*690.);targets.append(np.zeros(len(C)))
            C=np.zeros((m+2,d));C[:,offsets[f]:offsets[f+1]]=np.diff(np.pad(np.eye(m),((2,2),(0,0))),n=2,axis=0)[:,g]
            rows.append(C*5.);targets.append(np.zeros(len(C)))
        solution=np.linalg.lstsq(np.vstack(rows),np.concatenate(targets),rcond=1e-11)[0]
        correction=np.zeros((m,3))
        for f,g in enumerate(bl):correction[g,f]=solution[offsets[f]:offsets[f+1]]
        delta[ids]+=correction/ratio
        mov=A@correction
        raw=moving_projection(cam,nodes+((curve.basis_sparse(t5.ravel())[:,ids]@correction)/ratio).reshape(len(ii),5,1,3),ii)['uv']
        pixels=np.linalg.norm(raw-uv,axis=-1)
        central=(tt>=left-1e-7)&(tt<=right+1e-7)
        before=linear_world_residual(tt[central],com[central]);after=linear_world_residual(tt[central],(com+mov)[central])
        records[tag]=dict(source_span=[float(tt[0]),float(tt[-1])],source_in_air=[float(source[lo]),float(source[hi])],
            prior_xy_rms_mm=float(np.sqrt((before[:,:2]**2).sum(1).mean())*1000),new_xy_rms_mm=float(np.sqrt((after[:,:2]**2).sum(1).mean())*1000),
            prior_z_rms_mm=float(np.sqrt((before[:,2]**2).mean())*1000),new_z_rms_mm=float(np.sqrt((after[:,2]**2).mean())*1000),
            exact_original_image_shift_px=np.percentile(pixels[:,5:],[50,95,100]).tolist(),peak_world_correction_m=np.abs(mov).max(0).tolist(),
            exposed_support_z_change_m=float(np.max(abs(mov[~core,2]))),method='World COM objective evaluated on the preserved common-clock, fixed-camera body and attached equipment.')
    new=AbsoluteMotionCurve(curve.knots,curve.position_controls+delta,curve.rotation_controls,curve.edge_reference_quaternion,curve.axial_rotation,curve.detail)
    doc['joint_flight_inertia']=dict(parent=digest(parent/'candidate.npz'),method=digest(__file__),jumps=records)
    write(dest/'source.json',doc)
    prov=json.loads(str(packet['joint_source_fit_json']));prov.pop('contact',None);prov.update(mode=dest.name,inertia=doc['joint_flight_inertia'])
    save(dest,'candidate.npz',dict(packet)|curve_metadata(new),new,absolute_reference(ref,new),prov)
    with np.load(parent/'trajectory.npz') as z:compact=dict(z)
    compact.update(position=new.position_controls,candidate_sha256=digest(dest/'candidate.npz'))
    np.savez_compressed(dest/'trajectory.npz',**compact)
    shutil.copyfile(parent/'modes.npz',dest/'modes.npz')
    c=read_json(parent/'continuous_contact.json');c['airborne_com']=records;write(dest/'continuous_contact.json',c)
    write(ROOT/(dest.name+'_inertial.json'),doc['joint_flight_inertia']);print(records,flush=True)
if __name__=='__main__':run(*sys.argv[1:2])
