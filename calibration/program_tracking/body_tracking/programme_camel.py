"""Reconstruct an extended free leg from the sequence of turning native camera views."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from scipy.sparse import block_diag,diags,eye,kron
from scipy.sparse.linalg import spsolve
from .programme_world_motion import ProgrammeMotion,quat_matrices,make_quat,evaluate_fk
from .programme_world_fit import calibration
from .programme_world_ik import unit
from .programme_rail_refinement import end_pose
from .programme_transport_stability import repair
from .programme_seed import write_packet,log
from .action_clip_input import _sha256


def fit(reg,out,path,evidence,events,version):
    rec,pts,names,cam=calibration(reg);fn=ProgrammeMotion(path);packet=fn.packet
    data=json.loads(evidence.read_text(encoding='utf8'))
    if data['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong native camel reads')
    p=packet['pelvis_world_m'];mat=quat_matrices(packet['local_quaternion']);mount=packet['mount_local_m']
    state=evaluate_fk(p,mat,packet,mount);j,R,gear,_=state;result=mat.copy()
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:phases=dict(z)
    with np.load(out/'subject_review/spin_point_tracks.npz') as z:
        flow,fw=z['uv'],z['quality'];np.testing.assert_array_equal(pts,z['pts'])
    native=[]
    for name in names:
        with np.load(path.with_suffix('')/(name+'.npz')) as z:native.append(z['skate6_uv'])
    native=np.concatenate(native);scale=cam.info['metres_per_scene_unit']
    for event in json.loads(events.read_text(encoding='utf8'))['spin_holds']:
        if event['form']!='extended_camel':continue
        a,b=event['range'];f=int(event['support']=='left');mask=(fn.times>=a-.25)&(fn.times<=b+.25)
        ii=np.flatnonzero(mask);times=fn.times[ii];n=len(ii);phase=np.interp(times,fn.times[np.isfinite(phases['phase'])],phases['phase'][np.isfinite(phases['phase'])])
        turn=Rotation.from_rotvec(np.stack((0*phase,0*phase,phase),axis=1)).as_matrix()
        hip=j[ii,1+f];ankle=j[ii,7+f];boot=gear[ii,f,:3].mean(1)
        # Consecutive turns constrain depth even when the shoe points at the lens.
        reads=np.array([r['boot_centre_uv'] for r in data['rows'] if pts[ii[0]]<=r['pts']<=pts[ii[-1]] and r['foot']==('right' if f else 'left')])
        rows=np.array([np.searchsorted(pts[ii],r['pts']) for r in data['rows'] if pts[ii[0]]<=r['pts']<=pts[ii[-1]] and r['foot']==('right' if f else 'left')])
        if len(rows)<5:raise ValueError('Extended spin lacks source coverage')
        taper=np.clip(np.minimum(times-a+.25,b+.25-times)/.25,0,1);taper=taper*taper*(3-2*taper)
        centre2=native[ii,f,:3].mean(1)
        _,J=cam.with_jacobian(boot[:,None]/scale,ii);J=J[:,0]/scale
        A=J@turn;offset=centre2+(J@(hip-boot)[:,:,None]).squeeze(-1)
        target=reads-offset[rows];ref=np.linalg.lstsq(A[rows].reshape(-1,3),target.ravel(),rcond=None)[0]
        for _ in range(5):
            res=np.linalg.norm((A[rows]@ref)-target,axis=1);w=1/np.maximum(1,res/12)
            ref=np.linalg.lstsq((A[rows]*w[:,None,None]).reshape(-1,3),(target*w[:,None]).ravel(),rcond=None)[0]
        # Keep the identifiable roll of the skate; reject a transient reversed
        # shoe orientation when projection is shortened or the foot was lost.
        q=make_quat(turn.transpose(0,2,1)@R[ii,7+f])
        core=taper>.98;anchor=Rotation.from_quat(q[core]).mean().as_matrix()
        axis=Rotation.from_matrix(anchor.T@quat_matrices(q)).as_rotvec()
        good=np.exp(-.5*(np.linalg.norm(axis,axis=1)/.55)**2)
        local=gaussian_filter1d(axis*good[:,None],2.6,axis=0)/gaussian_filter1d(good,2.6).clip(.18)[:,None]
        orientation=turn@anchor@Rotation.from_rotvec(local).as_matrix()
        ref_uv=offset+(A@ref);obs=flow[ii,f].copy()
        weight=fw[ii,f]*np.exp(-.5*(np.linalg.norm(obs-ref_uv,axis=1)/22.)**2)
        weight[rows]=1;obs[rows]=reads
        sig=np.full(n,5.5);sig[rows]=3.0
        d1=diags([-1.,1.],[0,1],shape=(n-1,n));d2=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n))
        smooth=kron(d1.T@d1/.018**2+d2.T@d2/.006**2,eye(3))
        x=np.broadcast_to(ref,(n,3)).copy()
        rigid_offset=(orientation@mount[f,:3].mean(0))
        for _ in range(10):
            predicted=offset+(A@x[:,:,None]).squeeze(-1)
            resid=obs-predicted;w=weight/sig**2/np.maximum(1,np.linalg.norm(resid,axis=1)/10.)
            # Resolve the native readout for the changing shoe as well as the camera.
            dz=hip+(turn@x[:,:,None]).squeeze(-1)-boot
            rolling=np.gradient(dz,times,axis=0)*(cam.readout_times(ii)*(np.clip(predicted[:,1]/1079,0,1)-.5))[:,None]
            rhs=(J@rolling[:,:,None]).squeeze(-1)
            normal=A.transpose(0,2,1)@A*w[:,None,None]+np.eye(3)/.105**2
            target=(A.transpose(0,2,1)@(obs-offset-rhs)[:,:,None]).squeeze(-1)*w[:,None]+ref/.105**2
            v=x-(turn.transpose(0,2,1)@rigid_offset[:,:,None]).squeeze(-1)
            axis=unit(v);l1=np.linalg.norm(j[ii,4+f]-hip,axis=1);l2=np.linalg.norm(ankle-j[ii,4+f],axis=1)
            wanted=np.clip(np.linalg.norm(v,axis=1),.955*(l1+l2),.995*(l1+l2))
            wh=taper/.015**2
            normal+=axis[:,:,None]*axis[:,None,:]*wh[:,None,None]
            target+=axis*(wh*(wanted-np.linalg.norm(v,axis=1)+(axis*x).sum(1)))[:,None]
            x=spsolve((block_diag(normal)+smooth).tocsc(),target.ravel()).reshape(n,3)
        dest=hip+(turn@x[:,:,None]).squeeze(-1)-rigid_offset
        dp=np.zeros_like(p);dr=np.zeros_like(p);dp[ii]=(dest-ankle)*taper[:,None]
        dr[ii]=.14*taper[:,None]*Rotation.from_matrix(orientation@R[ii,7+f].transpose(0,2,1)).as_rotvec()
        for k,new in zip((1+f,4+f,7+f),end_pose(fn,p,state,f,dp,dr,cam)):result[ii,k]=new[ii]
    result=repair(p,result,packet)
    dest=path.parent/(version+'.npz')
    write_packet(dest,**dict(packet,local_quaternion=make_quat(result)))
    write_packet(path.parent/(version+'_phase.npz'),**phases)
    log(out,'original_extended_camel',readings=len(data['rows']),path=str(dest),sha256=_sha256(dest))
    return dest
