"""Refine native upper-limb reprojections and ice contact between leg spline controls."""
import json
import shutil
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d,median_filter
from scipy.spatial.transform import Rotation
from scipy.sparse import eye,diags
from scipy.sparse.linalg import splu
from fit_single_motion import PARENT,LEG,prepared,bind,save,write,digest,WORK
from runner_leg_contact import leg_geometry,solve_leg,turn,unit
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve,_exp
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference,curve_metadata
from calibration.program_tracking.body_tracking.joint_rotation_detail import JointRotationDetail
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from calibration.program_tracking.body_tracking.programme_joint_limits import authored_bases
from motion_overlay import moving_projection


BASE=WORK/'programme_fit'
OUT=WORK/'native_motion'


def arms(ref,cam,curve,source,*,recover=False,sleeve=False):
    """Damped block Gauss–Newton with the actual rolling-shutter residual at every trial."""
    target=source['source_uv_native']
    order=source['source_body_model_joint_ids'].argsort(1)
    xy=np.take_along_axis(target,order[:,:,None],1)[:,5:11]
    use=np.take_along_axis(source['source_observation_objective_use'],order,1)[:,5:11]&np.isfinite(xy).all(-1)
    clock=ref.p['pts']/12800.
    watch=np.arange(len(clock))
    if sleeve:
        # The black sleeve stays overhead while the bare arm passes the waist.
        # Several original detector rows duplicated the overhead wrist in both slots.
        watch=np.flatnonzero((clock>=160.80)&(clock<=161.48))
        from single_motion_hands import FILE
        with np.load(FILE) as hand:
            wrist=hand['raw'][watch,:,0,:2]
        for base in (2,4):
            raw=xy[watch,base:base+2].copy()
            order_y=np.argsort(raw[:,:,1],axis=1)
            rows=np.take_along_axis(raw,order_y[:,:,None],axis=1)
            good=np.isfinite(rows).all((1,2))&(np.diff(rows[:,:,1],axis=1)[:,0]>(35 if base==4 else 20))
            for side in range(2):
                complete=good.copy()
                positions=rows[:,side].copy()
                if base==4:
                    real=np.isfinite(wrist).all((1,2))&((wrist[:,1,1]-wrist[:,0,1])>40)
                    if side==0:
                        high=np.isfinite(rows[:,0]).all(1)
                        complete|=high
                    use_hand=real&~good
                    positions[use_hand]=wrist[use_hand,side]
                    complete|=real
                for axis in range(2):
                    v=np.interp(clock[watch],clock[watch][complete],positions[complete,axis])
                    xy[watch,base+side,axis]=gaussian_filter1d(median_filter(v,size=3,mode='nearest'),.8,mode='nearest')
                use[watch,base+side]=True
    ids=np.array([9,13,14,16,17,18,19])
    terminal=(16,17,18,19,20,21)
    ancestors=np.zeros((6,len(ids)))
    for p,k in enumerate(terminal):
        while k>0:
            ancestors[p,ids==k]=1
            k=ref.body.parents[k]
    B=curve.basis_sparse(ref.times[watch]).tocsr()
    n=B.shape[1]
    D=diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n))
    normal=splu((B.T@B+.02*eye(n)+.15*(D.T@D)).tocsc())
    eye3=np.eye(3)
    grip=json.loads(str(source['grasp_relations_json']))['grip_interval']
    holding=(ref.p['pts']>=grip['start_pts'])&(ref.p['pts']<=grip['end_pts'])
    def read(q,derivative):
        model=absolute_reference(ref,q);err=[];d=[]
        for ii in np.array_split(watch,(len(watch)+95)//96):
            t=(ref.times[ii,None]+cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)).ravel()
            st=model.at(t);coco=model.world(st)['coco'][:,5:11].reshape(len(ii),5,6,3)
            uv=moving_projection(cam,coco,ii)['uv']
            residual=np.where(use[ii,:,None],xy[ii]-uv,0)
            err.append(residual)
            if not derivative:continue
            state=model.at(ref.times[ii]);fk=fk_state(model,state,np.zeros((len(ii),69)))
            centers=fk['native_world'][:,ids]
            axes=fk['Q'][:,None]@fk['frames'][:,ids]
            lever=coco[:,2,:,None]-centers[:,None]
            dx=np.cross(axes.swapaxes(-1,-2)[:,None],lever[:,:,:,None,:])*ancestors[None,:,:,None,None]
            jac=cam.with_jacobian(coco[:,2],ii)[1]
            J=np.einsum('nvcd,nvjad->nvcja',jac,dx).reshape(len(ii),6,2,-1)
            # Large displacements retain a gradient. Image outliers cannot drive unlimited changes.
            w=np.sqrt(use[ii]/np.sqrt(1+(np.linalg.norm(residual,axis=-1)/30)**2))
            j=(J*w[:,:,None,None]).reshape(len(ii),12,-1)
            rhs=(residual*w[:,:,None]).reshape(len(ii),12)
            h=j.swapaxes(1,2)@j
            size=np.linalg.norm(uv[:,0]-uv[:,1],axis=-1)
            damping=(8+.12*size)**2
            h+=np.eye(len(ids)*3)[None]*damping[:,None,None]
            if holding[ii].any():
                # Preserve the current catching hand in three dimensions while reducing pixel residual.
                keep=dx[:,4].transpose(0,3,1,2).reshape(len(ii),3,-1)*ref.binding.ratio
                h+=(keep.swapaxes(1,2)@keep)*(holding[ii,None,None]*1800**2)
            d.append(np.linalg.solve(h,(j.swapaxes(1,2)@rhs[...,None]))[...,0])
        err=np.concatenate(err)
        score=float(np.sum((np.sqrt(1+(np.linalg.norm(err,axis=-1)/18)**2)-1)*use[watch])/use[watch].sum())
        return score,(np.concatenate(d) if d else None),np.percentile(np.linalg.norm(err,axis=-1)[use[watch]],[50,95,100]).tolist(),np.linalg.norm(err,axis=-1)
    history=[]
    if recover:
        # A wrong local minimum can place both arms on the same side of a
        # spinning torso. Re-initialize only the affected anatomical chain
        # where the prior arm covered these same source pixels.
        old_ref=bind(prepared,PARENT/'source.json',PARENT/'candidate.npz')[0]
        old=old_ref.absolute_curve
        _,_,_,cur_err=read(curve,False)
        with np.load(PARENT/'result.npz') as prior:
            past=np.linalg.norm(prior['COCO_uv'][:,5:11]-xy,axis=-1)
        ctrls=curve.rotation_controls.copy()
        def fkcontrols(mats):
            global_r=mats.copy()
            for j in range(1,22):global_r[:,j]=global_r[:,ref.body.parents[j]]@mats[:,j]
            return global_r
        before=fkcontrols(old.rotation_controls);current=fkcontrols(ctrls)
        knots=curve.knots;g=np.array([knots[j+1:j+4].mean() for j in range(len(ctrls))])
        delta=(cur_err-past)
        for f in range(2):
            w=np.where(use[:,4+f]&(past[:,4+f]<18),np.clip((delta[:,4+f]-9)/22,0,1),0)
            w=np.maximum(w,np.where(use[:,2+f]&(past[:,2+f]<15),np.clip((delta[:,2+f]-9)/22,0,1),0))
            if f==0:w[holding]=0
            w=np.interp(g,ref.times,maximum_filter1d(w,3,mode='nearest'))
            for joint in (13+f,16+f,18+f):
                p=ref.body.parents[joint]
                desired=current[:,p].swapaxes(-1,-2)@before[:,joint]
                diff=Rotation.from_matrix(ctrls[:,joint].swapaxes(-1,-2)@desired).as_rotvec()
                ctrls[:,joint]=ctrls[:,joint]@_exp(w[:,None]*diff)
                current[:,joint]=current[:,p]@ctrls[:,joint]
        edges=ctrls[:-1].swapaxes(-1,-2)@ctrls[1:]
        lift=Rotation.from_matrix(edges.reshape(-1,3,3)).as_quat().reshape(*edges.shape[:2],4)
        lift*=np.where((lift*curve.edge_reference_quaternion).sum(-1,keepdims=True)<0,-1,1)
        curve=AbsoluteMotionCurve(curve.knots,curve.position_controls,ctrls,lift,curve.axial_rotation,curve.detail)
    for iteration in range(35 if sleeve else 6 if recover else 10):
        score,target_d,summary,_=read(curve,True)
        history.append(summary)
        print('native arm projection',iteration,summary,flush=True)
        step=normal.solve(B.T@target_d).reshape(n,len(ids),3)
        length=np.linalg.norm(step,axis=-1,keepdims=True)
        step*=np.minimum(1,.14/np.maximum(length,1e-12))
        if sleeve:
            knots=curve.knots
            g=(knots[1:n+1]+knots[2:n+2]+knots[3:n+3])/3+clock[0]
            step*=np.interp(g,[160.80,160.91,161.37,161.48],[0,1,1,0])[:,None,None]
        accepted=False
        for alpha in (1.,.5,.2):
            mat=curve.rotation_controls.copy();mat[:,ids]=mat[:,ids]@_exp(step*alpha)
            rel=mat[:-1].swapaxes(-1,-2)@mat[1:]
            lift=Rotation.from_matrix(rel.reshape(-1,3,3)).as_quat().reshape(*rel.shape[:2],4)
            lift*=np.where((lift*curve.edge_reference_quaternion).sum(-1,keepdims=True)<0,-1,1)
            trial=AbsoluteMotionCurve(curve.knots,curve.position_controls,mat,lift,curve.axial_rotation,curve.detail)
            next_score,_,next_summary,_=read(trial,False)
            if next_score<score:
                trial.check_continuous_edge_update(curve)
                curve=trial;accepted=True;break
        if not accepted:break
    history.append(read(curve,False)[2])
    if sleeve:
        _,_,_,final_error=read(curve,False)
        i=np.abs(clock[watch]-161.08).argmin()
        history.append(dict(seconds=161.08,anatomical_wrist_px=xy[watch[i],4:].tolist(),residual_px=final_error[i,4:].tolist()))
    return curve,history


def ice(ref,q,mode,*,smooth_planes=True,check_solids=False):
    b=BladeTrajectory(BASE/'trajectory.npz')
    src=mode['pts']/12800.;support=mode['conditional_foot'].copy()
    support[src<=23.96]=True
    origin=b.source_origin
    if check_solids:
        from calibration.program_tracking.body_tracking.skate_physics import batch_features
        shell=ref.binding.deform(ref.binding.packet()['upper'],ref.binding.rigid_upper_shape[None])[0]
    axis=authored_bases(ref.body.J)[:2,:,0]
    times=q.detail.seconds.copy();vectors=q.detail.vectors.copy()
    def apply_grid():
        b.curve=AbsoluteMotionCurve(q.knots,q.position_controls,q.rotation_controls[:,np.r_[0,LEG]],
            q.edge_reference_quaternion[:,np.r_[0,LEG]],detail=JointRotationDetail(np.arange(1,7),times,vectors))
    def batches(n):
        return np.array_split(np.arange(n),(n+511)//512)
    apply_grid()
    ts=np.clip(times+origin,*src[[0,-1]])
    offset=[];fronts=[];lower=[]
    for ii in (batches(len(ts)) if smooth_planes else []):
        (h,k,a),(_,gk,_)=leg_geometry(b,ts[ii])
        line=unit(a-h);v=k-h
        offset.append(v-line*(line*v).sum(-1,keepdims=True))
        fronts.append(unit(-np.cross(turn(gk,axis),line)));lower.append(v)
    if smooth_planes:
        offset=np.concatenate(offset);front=np.concatenate(fronts);leg=np.concatenate(lower)
        speed=np.linalg.norm(np.gradient(leg,times,axis=0),axis=-1)
        sharp=maximum_filter1d((speed>7).astype(float),size=25,axis=0,mode='nearest')
        weight=gaussian_filter1d(sharp,5,axis=0,mode='nearest')
        smooth=gaussian_filter1d(offset,8,axis=0,mode='nearest')+.045*front*weight[...,None]
        pole=unit((1-weight[...,None])*offset+weight[...,None]*smooth)
        pole[weight<.0001]=np.nan
    for ii in (batches(len(ts)) if smooth_planes else []):
        if not np.isfinite(pole[ii]).any():continue
        h=b(ts[ii])['lowest_steel_m'][:,:,2]
        add=solve_leg(b,ts[ii],h,np.ones(len(ii),bool),np.zeros((len(ii),2,3)),axis,bend_pole=pole[ii])[0]
        vectors[ii]=(Rotation.from_rotvec(vectors[ii].reshape(-1,3))*Rotation.from_rotvec(add.reshape(-1,3))).as_rotvec().reshape(len(ii),6,3)
    apply_grid()
    levels=[]
    for iteration in range(10):
        # Check both quarters and the midpoint, including transitions to flight.
        intervals=np.diff(times)
        refine=(intervals>1./1600+1.e-10) if check_solids else np.ones(len(intervals),dtype=bool)
        if not refine.any():break
        inner=(times[:-1][refine,None]+intervals[refine,None]*np.array([.25,.5,.75])).ravel()
        insert=[];updates=[];worst=0.
        for ii in batches(len(inner)):
            t=inner[ii]+origin
            keep=(t>=src[0])&(t<=src[-1])
            t=t[keep];ii=ii[keep]
            if not len(t):continue
            state=b(t);h=state['lowest_steel_m'][:,:,2]
            k=np.clip(np.searchsorted(src,t,'right')-1,0,len(src)-1)
            j=np.minimum(k+1,len(src)-1)
            on=support[k]&support[j]
            target=np.where(on,0,np.maximum(0,h))
            if check_solids:
                rot=state['boot_rotation'];origin_m=state['origin_m']
                solid=batch_features(ref.binding,rot,origin_m/b.ratio)['height'].min(-1)
                upper=origin_m[:,:,2]+np.einsum('nfj,fvj->nfv',rot[:,:,2],shell).min(-1)*b.ratio
                target=np.where(on,target,np.maximum(target,h-np.minimum(solid,upper)))
            residual=np.max(abs(h-target),axis=1)
            worst=max(worst,float(residual.max()))
            bad=residual>.00004
            if not bad.any():continue
            t=t[bad];tt=inner[ii[bad]]
            h0,k0,a0=leg_geometry(b,t)[0];direction=unit(a0-h0)
            native=unit((k0-h0)-direction*((k0-h0)*direction).sum(-1,keepdims=True))
            add=solve_leg(b,t,target[bad],np.ones(len(t),bool),np.zeros((len(t),2,3)),axis,bend_pole=native)[0]
            old=b.curve.detail._spline(tt)
            values=(Rotation.from_rotvec(old.reshape(-1,3))*Rotation.from_rotvec(add.reshape(-1,3))).as_rotvec().reshape(len(t),6,3)
            insert.extend(tt);updates.extend(values)
        levels.append(dict(worst_m=worst,extra=len(insert)))
        print('inter-exposure ice',levels[-1],flush=True)
        if not insert:break
        order=np.argsort(np.r_[times,insert])
        times=np.r_[times,insert][order];vectors=np.concatenate([vectors,np.asarray(updates)])[order]
        apply_grid()
    return AbsoluteMotionCurve(q.knots,q.position_controls,q.rotation_controls,q.edge_reference_quaternion,q.axial_rotation,
                               JointRotationDetail(LEG,times,vectors)),levels


def main():
    OUT.mkdir(exist_ok=True)
    ref,cam,_,doc,packet=bind(prepared,BASE/'source.json',BASE/'candidate.npz')
    with np.load(BASE/'modes.npz') as z:mode=dict(z)
    with np.load(BASE/'result.npz') as s:q,history=arms(ref,cam,ref.absolute_curve,s)
    q,levels=ice(ref,q,mode)
    report=json.loads((BASE/'fit_summary.json').read_text(encoding='utf8'))
    report.update(native_arm_error_history_px=history,ice_subdivision=levels,refinement_sha256=digest(__file__),refined_from=digest(BASE/'candidate.npz'))
    doc['single_programme_joint_trajectory']=report
    write(OUT/'source.json',doc)
    save(OUT,'candidate.npz',packet|curve_metadata(q),q,absolute_reference(ref,q),report)
    with np.load(BASE/'trajectory.npz') as z:compact=dict(z)
    compact.update(detail_vectors=q.detail.vectors,detail_seconds=q.detail.seconds,candidate_sha256=digest(OUT/'candidate.npz'))
    np.savez_compressed(OUT/'trajectory.npz',**compact)
    shutil.copyfile(BASE/'modes.npz',OUT/'modes.npz')
    write(OUT/'fit_summary.json',report)


if __name__=='__main__':
    main()
