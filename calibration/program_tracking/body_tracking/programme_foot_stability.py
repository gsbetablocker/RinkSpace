"""Source-constrained depth and angular continuity of the two rigid skate trajectories."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.sparse import bsr_matrix,diags,kron,eye
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from .programme_seed import write_packet,log
from .programme_world_fit import calibration
from .programme_world_ik import unit
from .programme_world_motion import ProgrammeMotion,evaluate_fk,make_quat,quat_matrices
from .programme_rail_refinement import end_pose
from .programme_transport_stability import repair
from .action_clip_input import _sha256


def fit(reg,out,path,events,version):
    fn=ProgrammeMotion(path);packet=fn.packet;p=packet['pelvis_world_m'];n=len(p)
    loc=quat_matrices(packet['local_quaternion']);state=evaluate_fk(p,loc,packet,packet['mount_local_m'])
    j,R,gear,_=state;result=loc.copy();_,_,_,cam=calibration(reg);scale=cam.info['metres_per_scene_unit']
    stages=json.loads(events.read_text(encoding='utf8'))['spin_holds']
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:phase=z['phase']
    D2=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format='csr')
    D3=diags([-1.,3.,-3.,1.],[0,1,2,3],shape=(n-3,n),format='csr')
    smooth=kron(D2.T@D2/.008**2+D3.T@D3/.0023**2,eye(3),format='csr')
    for f in (0,1):
        hold=np.zeros(n)
        for ev in stages:
            if f!=int(ev['support']=='left'):continue
            a,b=ev['range'];hold=np.maximum(hold,np.clip(np.minimum(fn.times-a+.22,b+.22-fn.times)/.20,0,1))
        rate=np.zeros(n);valid=np.flatnonzero(np.isfinite(phase))
        for ix in np.split(valid,np.flatnonzero(np.diff(valid)>1)+1):
            if len(ix)>2:rate[ix]=np.gradient(np.unwrap(phase[ix]))*hold[ix]
        yaw=np.cumsum(rate)-.5*rate
        rotor=Rotation.from_rotvec(np.c_[0*yaw,0*yaw,yaw]).as_matrix();inv=rotor.transpose(0,2,1)
        # A gently moving origin keeps translation invariant across transitions
        # between rink axes and the skater's rotation axes.
        origin=gaussian_filter1d(p,5,axis=0,mode='nearest')
        middle=gear[:,f].mean(1)
        raw=(inv@(middle-origin)[:,:,None]).squeeze(-1)
        static,J=cam.with_jacobian(gear[:,f]/scale,np.arange(n));J/=scale
        ray=unit(middle-cam.midpoint['centre']*scale)
        A=J.mean(1)@rotor
        along=(inv@ray[:,:,None]).squeeze(-1)
        W=(A.transpose(0,2,1)@A)/2.0**2+(along[:,:,None]*along[:,None,:])/.063**2
        weight=bsr_matrix((W,np.arange(n),np.arange(n+1)),shape=(3*n,3*n)).tocsr()
        coord=spsolve(weight+smooth,weight@raw.ravel()).reshape(n,3)
        shift=(rotor@(coord-raw)[:,:,None]).squeeze(-1)
        transverse=shift-ray*(shift*ray).sum(1)[:,None]
        uv=(J.mean(1)@transverse[:,:,None]).squeeze(-1)
        shift-=transverse*(1-np.minimum(1.,4.0/np.linalg.norm(uv,axis=1).clip(.001)))[:,None]
        relative=inv@R[:,7+f];qs=make_quat(relative)
        # Smooth angular excursions in the transported frame. Body yaw during a
        # spin is restored exactly when mapping the fitted orientation back.
        filtered=unit(gaussian_filter1d(qs,1.55,axis=0,mode='nearest'))
        orientation=rotor@quat_matrices(filtered)
        ang=Rotation.from_matrix(orientation@R[:,7+f].transpose(0,2,1)).as_rotvec()
        around=gear[:,f]-middle[:,None]
        rotated=np.einsum('nij,nkj->nki',Rotation.from_rotvec(ang).as_matrix(),around)
        drift=np.linalg.norm((J@(rotated-around)[:,:,:,None]).squeeze(-1),axis=2).max(1)
        ang*=np.minimum(1.,3.0/drift.clip(.001))[:,None]
        inc=Rotation.from_rotvec(ang).as_matrix()
        lever=middle-j[:,7+f];delta=shift+lever-(inc@lever[:,:,None]).squeeze(-1)
        fixed=end_pose(fn,p,state,f,delta,.14*ang,cam)
        for k,new in zip((1+f,4+f,7+f),fixed):result[:,k]=new
    result=repair(p,result,packet)
    # These local rotations are measured in the wrist/elbow's own parent frame.
    # Their correction cannot displace a rigid boot.
    for k in [18,19,20,21,22,*range(25,55)]:
        for _ in range(3):
            q=make_quat(result[:,k]);v=2*np.arccos(abs((q[:-1]*q[1:]).sum(1)).clip(0,1))
            strength=gaussian_filter1d(maximum_filter1d(np.r_[v,0]>.42,size=13).astype(float),1.8)
            if not strength.any():break
            ref=unit(gaussian_filter1d(q,3.7,axis=0,mode='nearest'))
            ref*=np.where((q*ref).sum(1)<0,-1.,1.)[:,None]
            result[:,k]=quat_matrices(unit(q*(1-strength[:,None])+ref*strength[:,None]))
    q=path.parent/(version+'.npz');write_packet(q,**dict(packet,local_quaternion=make_quat(result)))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(path.parent/(version+'_phase.npz'),**dict(z))
    log(out,'continuous_skate_stability',frames=n,sha256=_sha256(q),path=str(q))
    return q
