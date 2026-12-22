"""Fit horizontal contact velocity and COM curvature without rotating visible blades away from the source."""
import json,shutil,sys
import numpy as np
from scipy.ndimage import gaussian_filter1d,binary_dilation
from scipy.sparse import diags,eye,vstack,hstack,block_diag
from scipy.sparse.linalg import spsolve
from runner_image_review import ROOT,WORK,OBS,PROJECT,read_json,write,digest
from runner_inertial_motion import athlete_com
from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference,curve_metadata
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from fit_transitions import bind,prepared
from source_joint_refit import save


def stats(v):
    return np.percentile(v,[50,95,99,100]).tolist() if len(v) else []


def run(suffix=''):
    p=WORK/('reviewed_motion'+suffix);dest=WORK/('skater_motion'+suffix);dest.mkdir(exist_ok=True)
    ref,cam,_,doc,packet=bind(prepared,p/'source.json',p/'candidate.npz')
    with np.load(p/'modes.npz') as z:pts=z['pts'];fixed=z['conditional_foot'];excluded=z['excluded']
    t=pts/12800;clock=t-t[0];n=len(t);curve=ref.absolute_curve;B=curve.basis_sparse(clock).tocsr()
    phases=read_json(PROJECT/'events/ankara_2026/programmes/okada_mei_sp/action_timeline_1119.json')['phases']
    glide=np.zeros(n,bool)
    for ph in phases:
        if any(s in ph['action'] for s in ('滑','压步','交叉步','弓步')):
            glide|=(pts>=ph['first_pts'])&(pts<ph['stop_pts_exclusive'])
    cut=np.flatnonzero(cam.shot_ids[:-1]!=cam.shot_ids[1:])
    near=np.zeros(n,bool)
    for i in cut:near[max(0,i-6):min(n,i+8)]=True
    enabled=glide|near
    locked=(t<=23.98)|excluded
    for a,b in [[47.72,50.54],[77.28,78.64],[116.74,118.18]]+read_json(ROOT/'unseen_body_protocol.json')['windows']:
        locked|=(t>=a-.12)&(t<=b+.12)
    active=binary_dilation(enabled,iterations=5)&~locked
    ids=np.setdiff1d(np.unique(B[active].indices),np.unique(B[~active].indices));X=B[:,ids];m=len(ids)
    window=enabled&~locked
    F=np.zeros((n,3));J=np.zeros((n,2,2));target=np.zeros((n,2));arms=np.ones(n);mass=ContinuousMassGeometry(ref)
    with np.load(WORK/'programme_motion/result.npz') as z:
        measured=z['source_uv_native'];use=z['source_observation_objective_use']
    with np.load(ROOT/'programme_motion_source_sides.npz') as z:sides=z['assigned']
    with np.load(ROOT/'programme_motion_material_translation.npz') as z:boot=z['source_shift_px']
    with np.load(ROOT/'paired_native_edges.npz') as z:direct=np.zeros((n,2),bool);direct[z['ix'],z['foot']]=True
    for i in range(0,n,80):
        ii=np.arange(i,min(n,i+80));st=ref.at(clock[ii]);pose=fk_state(ref,st,np.zeros((len(ii),69)))
        F[ii]=mass.com(mass.from_pose(pose)[0]);world=ref.world(st)['coco']
        uv,derivative=cam.with_jacobian(world,ii)
        valid=use[ii,5:13]&np.isfinite(measured[ii,5:13]).all(-1)
        from warnings import catch_warnings,simplefilter
        with catch_warnings():
            simplefilter('ignore',RuntimeWarning)
            torso=np.nan_to_num(np.nanmedian(np.where(valid[...,None],measured[ii,5:13]-uv[:,5:13],np.nan),axis=1))
        # Optical drift at a camera edit is credible only when the torso and at
        # least one source heel/ankle agree. Normal skating uses the exact old
        # image as reference for photometrically unsupported world depth.
        leg=measured[ii,15:]-uv[:,15:];normal=np.linalg.norm(leg,axis=-1)
        aligned=(leg*boot[ii]).sum(-1)>0
        usable=(sides[ii]==np.arange(2))&use[ii,15:]&aligned&(normal<85)
        adj=np.where(usable[...,None],leg,0).sum(1)/np.maximum(1,usable.sum(1))[:,None]
        goal=.75*torso+.25*adj;cap=np.where(near[ii],48.,6.)
        target[ii]=goal*np.minimum(1,cap/np.maximum(1e-8,np.linalg.norm(goal,axis=-1)))[:,None]
        J[ii]=derivative[:,[5,6,11,12,15,16],:,:2].mean(1)/ref.binding.ratio
        arms[ii]=1+direct[ii].any(1)*.65
    # Every velocity uses the same point of the metal at both neighboring poses.
    # Switching the point that attains the geometric minimum is not translation.
    fn=BladeTrajectory(p/'trajectory.npz');geom=fn(t);R=geom['boot_rotation'];o=geom['origin_m']
    local=np.einsum('nfji,nfj->nfi',R,geom['lowest_steel_m']-o)
    velocity=(o[2:]-o[:-2]+np.einsum('nfij,nfj->nfi',R[2:]-R[:-2],local[1:-1]))/.04
    vmat=(X[2:]-X[:-2])/.04;acmat=X[2:]+X[:-2]-2*X[1:-1]
    level=np.diff(F[:,:2],n=2,axis=0)
    smooth=gaussian_filter1d(level,2.6,axis=0,mode='nearest')
    rows=[];goals=[]
    def append(a,y):rows.append(a);goals.append(y)
    ii=np.flatnonzero(active)
    for k in range(2):
        append(hstack([X[ii].multiply((arms[ii]*J[ii,k,j])[:,None]) for j in range(2)]),arms[ii]*target[ii,k])
    good=np.flatnonzero(window[1:-1]&active[:-2]&active[2:]);ac=acmat[good]
    append(block_diag([ac*190.,ac*190.]),((smooth[good]-level[good])*190.).T.ravel())
    terms=[]
    for f in range(2):
        axis=R[1:-1,f,:2,0];norm=np.linalg.norm(axis,axis=-1)
        normal=axis[:,::-1]*[-1,1]/np.maximum(.001,norm)[:,None]
        moving=glide[1:-1]&~locked[1:-1]&fixed[:-2,f]&fixed[1:-1,f]&fixed[2:,f]&(norm>.65)
        k=np.flatnonzero(moving);skid=(velocity[k,f,:2]*normal[k]).sum(1)
        mat=hstack([vmat[k].multiply(normal[k,j,None]) for j in range(2)]).tocsr()
        append(mat*3.6,-skid*3.6);terms.append((mat,skid,k))
    d=diags([1,-2,1],[0,1,2],shape=(B.shape[1]-2,B.shape[1])).tocsr()[:,ids]
    append(block_diag([d*26.,d*26.]),np.zeros(2*d.shape[0]))
    append(eye(2*m)*10.,np.zeros(2*m))
    system=vstack(rows).tocsr();y=np.concatenate(goals)
    change=spsolve((system.T@system).tocsc(),system.T@y);inc=np.zeros_like(curve.position_controls);inc[ids,:2]=change.reshape(2,m).T
    shift=B@inc
    new=AbsoluteMotionCurve(curve.knots,curve.position_controls+inc/ref.binding.ratio,curve.rotation_controls,curve.edge_reference_quaternion,curve.axial_rotation,curve.detail)
    before=np.concatenate([abs(s) for _,s,_ in terms]);after=np.concatenate([abs(s+a@change) for a,s,_ in terms])
    ca=level/.02**2;cb=np.diff((F+shift)[:,:2],n=2,axis=0)/.02**2
    evidence=dict(parent=digest(p/'candidate.npz'),method=digest(__file__),full_body_rows=int(window.sum()),material_velocities=len(before),percentiles='P50 P95 P99 maximum',
        transverse_before_mps=stats(before),transverse_after_mps=stats(after),COM_acceleration_before_mps2=stats(np.linalg.norm(ca[good],axis=-1)),
        COM_acceleration_after_mps2=stats(np.linalg.norm(cb[good],axis=-1)),translation_metres=stats(np.linalg.norm(shift[active],axis=-1)),
        velocity_cross_cut_74_mps=np.linalg.norm(np.diff((F+shift)[np.isin(pts,np.round(np.array([74.10,74.12,74.14,74.16])*12800).astype(int)),:2],axis=0)/.02,axis=-1).tolist(),
        maximum_protected_shift_m=float(abs(shift[locked]).max()),approx_image_change_px=stats(np.linalg.norm((J@shift[:,:2,None])[:,:,0],axis=-1)[active]))
    doc['glide_translation_and_inertia']=evidence;write(dest/'source.json',doc)
    prov=json.loads(str(packet['joint_source_fit_json']));prov.pop('contact',None);prov.update(mode=dest.name,glide_inertia=evidence)
    save(dest,'candidate.npz',dict(packet)|curve_metadata(new),new,absolute_reference(ref,new),prov)
    with np.load(p/'trajectory.npz') as z:compact=dict(z)
    compact.update(position=new.position_controls,candidate_sha256=digest(dest/'candidate.npz'))
    np.savez_compressed(dest/'trajectory.npz',**compact);shutil.copyfile(p/'modes.npz',dest/'modes.npz');shutil.copyfile(p/'continuous_contact.json',dest/'continuous_contact.json')
    write(ROOT/(dest.name+'_glide.json'),evidence);print(evidence,flush=True)
if __name__=='__main__':run(*sys.argv[1:2])
