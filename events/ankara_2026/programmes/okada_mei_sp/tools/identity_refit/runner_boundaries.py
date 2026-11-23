"""Refit photo-supported ankle and root discrepancies at camera edits with one continuous 3D body."""
import json,shutil,sys
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.interpolate import CubicSpline
from scipy.sparse import diags,eye
from scipy.sparse.linalg import spsolve
from runner_image_review import ROOT,WORK,OBS,read_json,write,digest
from runner_leg_contact import support,leg_geometry,solve_leg
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve,_exp,_log
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference,curve_metadata
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.joint_rotation_detail import JointRotationDetail
from calibration.program_tracking.body_tracking.programme_joint_limits import authored_bases
from fit_transitions import prepared,bind
from source_joint_refit import save


def run(suffix=''):
    parent=WORK/('programme_motion'+suffix);dest=WORK/('reviewed_motion'+suffix);dest.mkdir(exist_ok=True)
    ref,cam,_,doc,packet=bind(prepared,parent/'source.json',parent/'candidate.npz')
    q=ref.absolute_curve;fn=BladeTrajectory(parent/'trajectory.npz')
    with np.load(parent/'modes.npz') as z:pts=z['pts'];cond=z['conditional_foot'];excluded=z['excluded']
    source=pts/12800;clock=source-source[0];n=len(pts)
    with np.load(WORK/'programme_motion/result.npz') as z:
        predicted=z['COCO_uv'];observed=z['source_uv_native'];usable=z['source_observation_objective_use']
    with np.load(ROOT/'programme_motion_source_sides.npz') as z:side=z['assigned'];kind=z['role']
    with np.load(ROOT/'programme_motion_material_translation.npz') as z:screen=z['source_shift_px'];weight=z['weight']
    with np.load(ROOT/'original_boot_envelopes.npz') as z:cloud=z['contour'];use=z['usable_points'];span=z['span']
    cut=np.flatnonzero(cam.shot_ids[:-1]!=cam.shot_ids[1:])
    fringe=np.zeros(n,bool)
    for i in cut:fringe[max(0,i-3):min(n,i+5)]=True
    # Source observations that disagree on side are only transferred if their
    # ankle lies on the same visible shoe at its new physical side.
    ankle=np.full((n,2,2),np.nan);active=np.zeros((n,2),bool)
    for donor in range(2):
        for foot in range(2):
            ii=np.flatnonzero((side[:,donor]==foot)&(kind[:,donor]!='ambiguous partial or overlapping source'))
            v=observed[ii,15+donor]-predicted[ii,15+foot]
            agreed=np.sum(v*screen[ii,foot],axis=-1)>1
            # Either the adjacent optical boundary and the anatomical ankle move
            # together, or the close source silhouette alone supports its ankle.
            d=np.linalg.norm(v,axis=-1)
            ok=usable[ii,15+donor]&(weight[ii,foot]>.12)&(d<np.maximum(18.,.85*span[ii,donor]))&(agreed|(d<7.))
            jj=ii[ok];ankle[jj,foot]=v[ok];active[jj,foot]=True
    # Preserve the separately measured airborne solutions and frozen challenge.
    protect=(source<=23.98)|excluded
    frozen=read_json(ROOT/'unseen_body_protocol.json')['windows']
    for a,b in frozen+[[47.72,50.54],[77.28,78.64],[116.74,118.18]]:
        protect|=(source>=a-.16)&(source<=b+.16)
    valid=fringe&~protect
    # Source side corrections elsewhere may change the interpretation of a mask
    # while leaving both correctly positioned physical shoes alone.
    alias=(kind=='physical side inferred from distinct opposite ankle').any(1)
    valid|=alias&~protect
    frames=np.flatnonzero(valid);extra=np.zeros((n,2,3));root=np.zeros((n,3))
    ankle_err=np.nan_to_num(ankle)
    body=np.nanmedian(np.where(usable[:,:,None],observed-predicted,np.nan)[:,[5,6,11,12]],axis=1)
    ratio=ref.binding.ratio
    for ii in np.array_split(frames,1+len(frames)//32):
        (hip,knee,a),_=leg_geometry(fn,source[ii])
        # Each camera's native distortion, lens and row timing are differentiated.
        _,J=cam.with_jacobian(np.concatenate((hip.mean(1)[:,None],a),1)/ratio,ii);J=J/ratio
        for k,i in enumerate(ii):
            if not active[i].any():continue
            fbody=np.nan_to_num(body[i]);common=fbody.copy()
            legs=ankle_err[i,active[i]]
            if len(legs)==2 and np.dot(legs[0],legs[1])>0:
                common=.66*fbody+.34*legs.mean(0)
            # The shared pelvis follows corroborated body motion at an edit only.
            if fringe[i]:
                b=J[k,0,:,:2];scale=np.linalg.norm(b[0])*.25
                dx=np.linalg.solve(b.T@b+np.eye(2)*max(.01,scale**2),b.T@common)
                root[i,:2]=dx*min(1.,.10/max(.001,np.linalg.norm(dx)))
            for f in np.flatnonzero(active[i]):
                d=ankle_err[i,f];cue=screen[i,f]
                desired=.70*d+.30*cue if fringe[i] else .38*d+.62*cue
                delta=desired-J[k,1+f]@root[i]
                A=J[k,1+f].copy()
                if cond[i,f]:A[:,2]=0
                scale=np.linalg.norm(A[0])*.22
                shift=np.linalg.solve(A.T@A+np.eye(3)*max(.01,scale**2),A.T@delta)
                extra[i,f]=shift*min(1.,.11/max(.001,np.linalg.norm(shift)))
    # Fit the shared root in its own native basis, with exact zero outside
    # these same source neighborhoods. No spline touches the reserved footage.
    B=q.basis_sparse(clock).tocsr();win=binary_dilation(valid,iterations=4)&~protect
    locked=np.unique(B[~win].indices);ids=np.setdiff1d(np.unique(B[valid].indices),locked)
    X=B[:,ids];D=diags([1.,-2.,1.],[0,1,2],shape=(B.shape[1]-2,B.shape[1])).tocsr()[:,ids]
    adj=np.zeros_like(q.position_controls);adj[ids]=spsolve((X.T@X+.025*D.T@D+.002*eye(len(ids))).tocsc(),X.T@root)
    # Account exactly for the root motion actually achieved on the native clock.
    actual=B@adj
    extra+=(root-actual)[:,None,:]
    extra[~valid]=0.
    # Interpolate world targets across native source exposures inside the fixed
    # edit margin. The existing original shoe attitude and its mounting stay rigid.
    from scipy.interpolate import PchipInterpolator
    interpolation=PchipInterpolator(clock,extra,axis=0)
    detail=q.detail;v=detail.vectors.copy();sec=detail.seconds
    runs=np.arange(len(sec));ii=np.clip(np.searchsorted(clock,sec),0,n-1)
    use=((win[ii])|(win[np.maximum(ii-1,0)]))&(sec>=clock[0])&(sec<=clock[-1])
    knee_axis=authored_bases(ref.body.J)[:2,:,0]
    updates=np.zeros_like(v)
    for ids_f in np.array_split(runs[use],1+use.sum()//480):
        if not len(ids_f):continue
        st=sec[ids_f];t=st+source[0];w,live,_=support(t,source,cond,cam.shot_ids,excluded)
        shift=interpolation(st);floor=fn(t)['lowest_steel_m'][:,:,2]
        desired=np.where(w>1-1e-8,floor,np.maximum(0,floor+shift[:,:,2]*(1-w)))
        shift[:,:,2]=0
        dv,*_=solve_leg(fn,t,desired,live,shift,knee_axis)
        merged=_log(_exp(v[ids_f])@_exp(dv))
        mask=np.linalg.norm(dv,axis=-1)>1e-10
        v[ids_f]=np.where(mask[:,:,None],merged,v[ids_f]);updates[ids_f]=dv
    native=JointRotationDetail(detail.joints,sec,v)
    fitted=AbsoluteMotionCurve(q.knots,q.position_controls+adj/ratio,q.rotation_controls,q.edge_reference_quaternion,q.axial_rotation,native)
    report=dict(parent=digest(parent/'candidate.npz'),method=digest(__file__),association=digest(ROOT/'programme_motion_source_sides.npz'),
        original_clock_intervals=np.array([source[starts] for starts in np.flatnonzero(valid)]).tolist(),moving_samples=int((np.linalg.norm(updates,axis=-1).max(1)>1e-7).sum()),
        maximum_root_m=float(np.linalg.norm(actual,axis=1).max()),source_before_ankle_px=np.linalg.norm(ankle_err[valid],axis=-1).max(axis=0).tolist())
    doc['source_edit_refit']=report;write(dest/'source.json',doc)
    prov=json.loads(str(packet['joint_source_fit_json']));prov.pop('contact',None);prov.update(mode=dest.name,edit_refit=report)
    save(dest,'candidate.npz',dict(packet)|curve_metadata(fitted),fitted,absolute_reference(ref,fitted),prov)
    with np.load(parent/'trajectory.npz') as z:compact=dict(z)
    compact.update(position=fitted.position_controls,detail_vectors=v,candidate_sha256=digest(dest/'candidate.npz'))
    np.savez_compressed(dest/'trajectory.npz',**compact)
    shutil.copyfile(parent/'modes.npz',dest/'modes.npz');shutil.copyfile(parent/'continuous_contact.json',dest/'continuous_contact.json')
    write(ROOT/(dest.name+'_edit.json'),report)
    print('source edit refit',len(frames),report['moving_samples'],report['maximum_root_m'],flush=True)

if __name__=='__main__':run(*sys.argv[1:2])
