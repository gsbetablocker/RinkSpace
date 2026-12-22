"""Compare the whole motion and its four flights on identical physical clocks."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.programme_anatomy import hinge_angles
from whole_pose_audit import BASE,OUT,hinges,log
from query_single_motion import ProgrammeMotion
from runner_image_review import write,digest
from jump_exit_refit import EXITS


def stats(x):
    return dict(zip(('median','p95','max'),np.percentile(x,[50,95,100]).tolist()))


def inspect(folder):
    m=ProgrammeMotion(folder);blade=BladeTrajectory(folder/'trajectory.npz');angles=hinges(m)
    pts=m.pts;native=pts/12800
    t=np.sort(np.r_[native,(native[1:]+native[:-1])*.5])
    data={k:[] for k in ('native22_m','root_rotation','body_local_rotation','system_com_m','blade_centerline_m','lowest_steel_m')}
    err=0.;root=[]
    for chunk in np.array_split(t,(len(t)+159)//160):
        q=m(chunk,surface=False);compact=blade(chunk)
        err=max(err,float(abs(compact['running_edges_m'].mean(2)-q['blade_centerline_m']).max()))
        for k in data:
            data[k].extend(q[k][:,:,::40] if k=='blade_centerline_m' else q[k])
    assert err<2e-8
    j,Q,r,com,edge,low=[np.asarray(x) for x in data.values()]
    signed=np.stack([np.rad2deg(hinge_angles(r[:,i-1],v)).T for i,v in zip((4,5,18,19),angles)],axis=1)
    rotation=r[:-2].swapaxes(-1,-2)@r[2:]
    w=Rotation.from_matrix(rotation.reshape(-1,3,3)).as_rotvec().reshape(len(rotation),21,3)
    angular_change=np.pad(np.rad2deg(np.linalg.norm(w[2:]-w[:-2],axis=-1)),((2,2),(0,0)))
    def difference(x):return (x[4:]-2*x[2:-2]+x[:-4])/.02**2
    jlocal=(Q[:,None].swapaxes(-1,-2)@(j-j[:,:1])[...,None])[...,0]
    acc=np.pad(np.linalg.norm(difference(jlocal),axis=-1),((2,2),(0,0)))
    net=np.pad(np.linalg.norm(difference(com),axis=-1),(2,2))
    v=(edge[2:,:,1]-edge[:-2,:,1])/.02
    v=np.pad(v,((1,1),(0,0),(0,0)),mode='edge')
    axis=edge[:,:,-1,:2]-edge[:,:,0,:2];axis/=np.linalg.norm(axis,axis=-1,keepdims=True).clip(.001)
    slide=np.abs(axis[:,:,0]*v[:,:,1]-axis[:,:,1]*v[:,:,0])
    with np.load(folder/'modes.npz') as z:
        stance=np.repeat(z['conditional_foot'],2,axis=0)[:len(t)]
        schedule=z['jump_source_events']
    reports={}
    for row,(name,*_) in zip(schedule,EXITS):
        begin,off,on,end,_,_=row
        sel=(t>=off)&(t<=on)
        tau=t[sel]-off;y=com[sel]
        gravity=np.stack([0*tau,0*tau,-4.905*tau**2],1)
        X=np.stack([np.ones(len(tau)),tau],1)
        residual=y-gravity-X@np.linalg.lstsq(X,y-gravity,rcond=None)[0]
        reports[name]=dict(flight=[float(off),float(on)],COM_ballistic_RMS_cm=float(100*np.sqrt(np.mean(np.sum(residual**2,axis=1)))),
            horizontal_and_vertical_acceleration_rms=np.sqrt((difference(com)[sel[2:-2]]**2).mean(0)).tolist(),
            local_rotation_change_deg=stats(angular_change[sel]),spine1_step_change_deg=stats(angular_change[sel,2]),
            joint_acceleration_mps2=stats(acc[sel]))
    native_idx=np.arange(len(t))%2==0
    diagnostic=dict(source_count=len(native),evaluations=len(t),compact_max_m=err,
        knee_below_minus18_exposures=(signed[native_idx,:2,0]<-18).sum(0).tolist(),
        elbow_below_minus24_exposures=(signed[native_idx,2:,0]<-24).sum(0).tolist(),
        joint_signed_ranges=np.stack([signed[:,:,0].min(0),signed[:,:,0].max(0)],1).tolist(),
        angular_change_deg=stats(angular_change[2:-2]),joint_acceleration_mps2=stats(acc[2:-2]),
        support_lateral_speed_mps=stats(slide[stance]),system_COM_acceleration_mps2=stats(net[2:-2]),
        support_lowest_z_m=stats(low[:,:,2][stance]),jumps=reports)
    file=OUT/(folder.name+'_kinematics.npz')
    np.savez_compressed(file,t=t,signed=signed,angular_change=angular_change,acc=acc,com=com,
        conditional_support=stance,lateral_speed=slide,lowest_z=low[:,:,2],root=j[:,0],blade=edge)
    write(file.with_suffix('.json'),dict(model=digest(folder/'candidate.npz'),**diagnostic))
    log('kinematics',model=folder.name,lutz=reports['3Lz'],knees=diagnostic['knee_below_minus18_exposures'])


if __name__=='__main__':
    import sys
    inspect(Path(sys.argv[1]))
