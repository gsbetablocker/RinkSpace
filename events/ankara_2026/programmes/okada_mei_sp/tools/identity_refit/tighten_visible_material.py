"""Refine an exposed skate tip at its actual scanline with the recorded contact height."""
import json
import shutil
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from occluded_skates import LEG, batched
from runner_image_review import WORK, digest, write
from query_single_motion import ProgrammeMotion
from runner_leg_contact import solve_leg, leg_geometry, unit
from fit_single_motion import save
from fit_transitions import bind, prepared
from whole_camera_overlay import row_project
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference, curve_metadata
from calibration.program_tracking.body_tracking.joint_rotation_detail import JointRotationDetail
from calibration.program_tracking.body_tracking.programme_joint_limits import authored_bases


BASE=WORK/'visible_parts'
OUT=WORK/'crossing_motion'
WINDOWS=((46.80,47.66),(187.02,187.96))


def fit_window(m, compact, start, end, marks, weights):
    ids=np.flatnonzero((m.pts>=round(start*12800))&(m.pts<=round(end*12800)))
    seconds=m.pts[ids]/12800.
    observed=marks[ids]
    confidence=weights[ids]
    times=[];image=[];jac=[]
    for index,sec,raw_uv,valid in zip(ids,seconds,observed,confidence):
        readout=m.camera.readout_times(np.array([index]))[0]
        sample=sec+np.linspace(-.5,.5,5)*readout
        body,shoe,line=m.nodes(sample)
        native=np.concatenate([shoe[:,0,[0,1,5,3]],line[:,0]],axis=1)
        center=body[:,7,None]
        variants=[native]
        for axis in np.eye(3)[:2]:
            variants.append(native+axis*.001/compact.ratio)
        rz=Rotation.from_rotvec([0,0,.01]).as_matrix()
        variants.append(center+(native-center)@rz.T)
        uv=row_project(m.camera,index,np.concatenate(variants,axis=1))[0][:,:2]
        p,*dh=np.split(uv,4)
        # One unit in the third coefficient is ten radians about world vertical.
        jac.append(np.stack([(q-p)/.001 for q in dh],axis=-1))
        image.append(p)
        row=np.average(raw_uv[valid>0,1],weights=valid[valid>0]) if (valid>0).any() else np.mean(p[:,1])
        times.append(sec+(row/1079.-.5)*readout)
    image=np.asarray(image);jac=np.asarray(jac)
    n=len(ids);x=np.zeros((n,3))
    for _ in range(6):
        coefficients=[];rhs=[]
        def add(k,A,b,w):
            A=np.atleast_2d(A);b=np.atleast_1d(b)
            row=np.zeros((len(b),n,3));row[:,k]=A
            coefficients.extend(row.reshape(len(b),-1)*w);rhs.extend(b*w)
        moved=image+np.einsum('nvjk,nk->nvj',jac,x)
        for i in range(n):
            for k,strength in enumerate((.26,1.,1.4,1.,1.2,1.2)):
                if confidence[i,k]<=0:continue
                if k<4:
                    A=jac[i,k];d=observed[i,k]-image[i,k]
                else:
                    u=moved[i,4:];edge=np.diff(u,axis=0)
                    v=observed[i,k]-u[:-1]
                    h=np.clip((v*edge).sum(1)/np.maximum(1.e-12,(edge*edge).sum(1)),0,1)
                    seg=np.linalg.norm(v-h[:,None]*edge,axis=1).argmin()
                    frac=h[seg];k0=seg+4
                    A=(1-frac)*jac[i,k0]+frac*jac[i,k0+1]
                    d=observed[i,k]-(1-frac)*image[i,k0]-frac*image[i,k0+1]
                    if 0<frac<1 or (seg not in (0,len(edge)-1)):
                        normal=unit(edge[seg][::-1]*[-1,1])
                        A=normal@A;d=normal@d
                residual=np.linalg.norm(d-A@x[i])
                w=np.sqrt(strength*confidence[i,k]/max(1.,residual/4.))
                add(i,A,d,w)
            add(i,np.diag([15.,15.,70.]),np.zeros(3),1.)
        for order,scale in [(1,45.),(2,95.)]:
            K=np.diff(np.eye(n),n=order,axis=0)
            M=np.kron(K,np.diag([scale,scale,scale*1.2]))
            coefficients.extend(M);rhs.extend(np.zeros(len(M)))
        fixed=(np.asarray(seconds)-start<.045)|(end-np.asarray(seconds)<.045)
        mat=np.asarray(coefficients).reshape(-1,n,3)[:,~fixed].reshape(len(rhs),-1)
        x[~fixed]=np.linalg.lstsq(mat,rhs,rcond=None)[0].reshape(-1,3)
    return PchipInterpolator(times,x,axis=0),float(np.max(np.linalg.norm(x[:,:2],axis=1)))


def run():
    OUT.mkdir(exist_ok=True)
    m=ProgrammeMotion(BASE);q=m.ref.absolute_curve;b=BladeTrajectory(BASE/'trajectory.npz')
    with np.load(BASE/'visible_observations.npz') as z:
        marks=z['material_uv'];weights=z['weight']
    curves=[fit_window(m,b,a,c,marks,weights) for a,c in WINDOWS]
    vec=q.detail.vectors.copy();sec=q.detail.seconds+b.source_origin
    axes=authored_bases(m.ref.body.J)[:2,:,0]
    for spline,_ in curves:
        ids=np.flatnonzero((sec>=spline.x[0])&(sec<=spline.x[-1]))
        for batch in batched(len(ids),256):
            ii=ids[batch];t=sec[ii];shift=spline(t)
            (hip,knee,ankle),(_,_,ga)=leg_geometry(b,t)
            direction=unit(ankle-hip)
            pole=unit(knee-hip-direction*((knee-hip)*direction).sum(-1,keepdims=True))
            pole[:,1]=np.nan
            delta=np.zeros_like(ankle);delta[:,0,:2]=shift[:,:2]
            add=solve_leg(b,t,b(t)['lowest_steel_m'][:,:,2],np.ones(len(t),bool),delta,axes,bend_pole=pole,full_reach=True)[0]
            # IK retains the ankle's global orientation. Apply its separate axial turn.
            y=Rotation.from_rotvec(np.outer(shift[:,2]*10,[0,0,1])).as_matrix()
            ankle_delta=Rotation.from_matrix(ga[:,0].swapaxes(-1,-2)@y@ga[:,0])
            add[:,4]=(Rotation.from_rotvec(add[:,4])*ankle_delta).as_rotvec()
            for joint in (0,2,4):
                vec[ii,joint]=(Rotation.from_rotvec(vec[ii,joint])*Rotation.from_rotvec(add[:,joint])).as_rotvec()
    q=AbsoluteMotionCurve(q.knots,q.position_controls,q.rotation_controls,q.edge_reference_quaternion,q.axial_rotation,
                          JointRotationDetail(LEG,q.detail.seconds,vec))
    ref,_,_,doc,packet=bind(prepared,BASE/'source.json',BASE/'candidate.npz')
    note=json.loads((BASE/'fit_summary.json').read_text('utf8'))
    note['exposed_tip_refit']=dict(parent=digest(BASE/'candidate.npz'),source_windows=WINDOWS,
                                  maximum_requested_horizontal_shift_m=[size for _,size in curves])
    doc['single_programme_joint_trajectory']=note;write(OUT/'source.json',doc)
    save(OUT,'candidate.npz',packet|curve_metadata(q),q,absolute_reference(ref,q),note)
    with np.load(BASE/'trajectory.npz') as z:compact=dict(z)
    compact.update(detail_vectors=vec,candidate_sha256=digest(OUT/'candidate.npz'))
    np.savez_compressed(OUT/'trajectory.npz',**compact)
    for name in ('modes.npz','visible_observations.npz'):
        shutil.copyfile(BASE/name,OUT/name)
    write(OUT/'fit_summary.json',note)


if __name__=='__main__':
    run()
