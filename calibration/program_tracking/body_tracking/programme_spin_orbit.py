"""Recover the turning free skate from neighbouring views across changes of spin position."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.sparse import block_diag,diags,kron,eye
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from .action_clip_input import _sha256
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,quat_matrices,make_quat,evaluate_fk
from .programme_world_ik import unit
from .programme_rail_refinement import end_pose
from .programme_transport_stability import repair
from .programme_seed import write_packet,log


def fit(reg,out,path,details,events,camel,version):
    rec,clock,names,cam=calibration(reg);fn=ProgrammeMotion(path);pack=fn.packet;n=len(clock)
    prog=json.loads(events.read_text(encoding='utf8'));marks=json.loads(details.read_text(encoding='utf8'))
    checks=json.loads(camel.read_text(encoding='utf8'))
    for d in (prog,marks,checks):
        if d['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong native spin source')
    evidence=[r for r in marks['free_boot_pixels']['rows']+prog['free_boot_pixels']['rows'] if r['role']=='fit']+checks['rows']
    with np.load(out/'subject_review/spin_point_tracks.npz') as z:
        np.testing.assert_array_equal(z['pts'],clock);xy=z['uv'];confidence=z['quality']
    direct=np.zeros_like(confidence,bool)
    for r in evidence:
        i=np.searchsorted(clock,r['pts']);f=int(r['foot']=='right')
        if clock[i]!=r['pts']:raise ValueError('Missing original exposure')
        xy[i,f]=r['boot_centre_uv'];confidence[i,f]=1.;direct[i,f]=True
    native=[]
    for name in names:
        with np.load(path.with_suffix('')/(name+'.npz')) as z:native.append(z['skate6_uv'])
    native=np.concatenate(native);p=pack['pelvis_world_m'];mat=quat_matrices(pack['local_quaternion']);mount=pack['mount_local_m']
    state=evaluate_fk(p,mat,pack,mount);j,R,gear,_=state;result=mat.copy();scale=cam.info['metres_per_scene_unit']
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:phases=dict(z)
    known=np.isfinite(phases['phase']);yaw=np.interp(fn.times,fn.times[known],phases['phase'][known])
    turn=Rotation.from_rotvec(np.c_[yaw*0,yaw*0,yaw]).as_matrix();inv=turn.transpose(0,2,1)
    for f in (0,1):
        intervals=[]
        for e in prog['spin_holds']:
            if f!=int(e['support']=='left'):continue
            a,b=e['range']
            if intervals and a-intervals[-1][1]<1.5:intervals[-1][1]=b
            else:intervals.append([a,b])
        for a,b in intervals:
            ii=np.flatnonzero((fn.times>a-.24)&(fn.times<b+.24));m=len(ii);t=fn.times[ii]
            centre=gear[ii,f,:3].mean(1);origin=p[ii];old=(inv[ii]@(centre-origin)[:,:,None]).squeeze(-1)
            _,J=cam.with_jacobian(centre[:,None]/scale,ii);J=J[:,0]/scale;A=J@turn[ii]
            native2=native[ii,f,:3].mean(1);extra=xy[ii,f]-native2;quality=confidence[ii,f]
            taper=np.clip(np.minimum(t-a+.24,b+.24-t)/.24,0,1);taper=taper*taper*(3-2*taper)
            d1=diags([-1.,1.],[0,1],shape=(m-1,m));d2=diags([1.,-2.,1.],[0,1,2],shape=(m-2,m))
            d3=diags([-1.,3.,-3.,1.],[0,1,2,3],shape=(m-3,m))
            smooth=kron(d1.T@d1/.031**2+d2.T@d2/.006**2+d3.T@d3/.0027**2,eye(3))
            x=old.copy();old_uv=(A@old[:,:,None]).squeeze(-1)
            burst=np.linalg.norm(d2@old,axis=1)
            risk=gaussian_filter1d(maximum_filter1d(np.r_[0,burst,0],9),2,mode='nearest')
            for _ in range(12):
                shift=(turn[ii]@(x-old)[:,:,None]).squeeze(-1)
                rolling=np.gradient(shift,t,axis=0)*(cam.readout_times(ii)*(native2[:,1].clip(0,1079)/1079-.5))[:,None]
                du=(A@(x-old)[:,:,None]+J@rolling[:,:,None]).squeeze(-1)
                direct_w=np.where(direct[ii,f],1/2.7**2,quality**2/5.**2)
                obs_w=direct_w/np.maximum(1,np.linalg.norm(du-extra,axis=1)/8.)
                keep_w=1/(3.5+np.minimum(risk*150,11))**2/np.maximum(1,np.linalg.norm(du,axis=1)/7.)
                prior=(1/.19**2+(1-taper)**2/.014**2)
                corr=(J@rolling[:,:,None]).squeeze(-1)
                total=obs_w+keep_w
                normal=A.transpose(0,2,1)@A*total[:,None,None]+np.eye(3)*prior[:,None,None]
                target=total[:,None]*(old_uv-corr)+obs_w[:,None]*extra
                rhs=(A.transpose(0,2,1)@target[:,:,None]).squeeze(-1)+prior[:,None]*old
                proposal=spsolve((block_diag(normal)+smooth).tocsc(),rhs.ravel()).reshape(m,3)
                x=.4*x+.6*proposal
            shift=(turn[ii]@(x-old)[:,:,None]).squeeze(-1)
            # In a steady pose retain the previous high-quality 2D registration.
            # Apply larger depth corrections only around incoherent local motion.
            alpha=np.clip((risk-.009)/.048,0,1)*taper
            qs=make_quat(inv[ii]@R[ii,7+f]);ref=unit(gaussian_filter1d(qs,2.5,axis=0,mode='nearest'))
            target_R=turn[ii]@quat_matrices(ref)
            ang=Rotation.from_matrix(target_R@R[ii,7+f].transpose(0,2,1)).as_rotvec()
            rel=gear[ii,f]-centre[:,None];rot=Rotation.from_rotvec(ang).as_matrix()
            dr=(rot[:,None]@rel[:,:,:,None]).squeeze(-1)-rel
            image=np.linalg.norm((J[:,None]@dr[:,:,:,None]).squeeze(-1),axis=2).max(1)
            ang*=np.minimum(1.,3.2/image.clip(.001))[:,None]*alpha[:,None]
            lever=centre-j[ii,7+f];change=shift*alpha[:,None]+lever-(Rotation.from_rotvec(ang).as_matrix()@lever[:,:,None]).squeeze(-1)
            dp=np.zeros_like(p);rv=np.zeros_like(p);dp[ii]=change;rv[ii]=.14*ang
            fixed=end_pose(fn,p,state,f,dp,rv,cam)
            for k,values in zip((1+f,4+f,7+f),fixed):result[ii,k]=values[ii]
    result=repair(p,result,pack,anatomy_only=True)
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(pack,local_quaternion=make_quat(result)))
    write_packet(path.parent/(version+'_phase.npz'),**phases)
    log(out,'coherent_moving_free_skate',source_reads=len(evidence),path=str(dest),sha256=_sha256(dest))
    return dest
