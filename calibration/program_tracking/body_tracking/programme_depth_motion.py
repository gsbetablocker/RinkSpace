"""Suppress unobserved depth flicks while keeping the native rigid-skate projections."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d,minimum_filter1d
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_seed import write_packet,log
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,quat_matrices,evaluate_fk,make_quat
from .programme_rail_refinement import end_pose
from .programme_transport_stability import repair
from .programme_world_ik import unit


def coordinate_fit(point,axes,operators,prior):
    matrices=[];targets=[]
    for D,sigma in operators:
        for c in range(3):
            matrices.append(D@diags(axes[:,c])/sigma)
            targets.append(-(D@point[:,c])/sigma)
    normal=diags(1/prior**2);rhs=np.zeros(len(point))
    for A,y in zip(matrices,targets):
        normal=normal+A.T@A;rhs+=A.T@y
    return spsolve(normal.tocsc(),rhs)


def fit(reg,out,path,events,version):
    fn=ProgrammeMotion(path);pack=fn.packet;rec,pts,names,cam=calibration(reg)
    n=len(pts);p=pack['pelvis_world_m'];mat=quat_matrices(pack['local_quaternion'])
    mount=pack['mount_local_m'];state=evaluate_fk(p,mat,pack,mount);j,R,gear,_=state
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:phases=dict(z)
    evidence=json.loads(events.read_text(encoding='utf8'));phase=phases['phase']
    if evidence['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong native time record')
    rate=np.zeros(n-1);air=np.zeros(n)
    for event in evidence['rotations']:
        a,b=event['range'];i=np.where((fn.times>=a)&(fn.times<=b)&np.isfinite(phase))[0]
        if len(i)<3:continue
        increments=np.gradient(np.unwrap(phase[i]))
        positions=np.arange(max(0,i[0]-8),min(n-1,i[-1]+8))
        strength=np.clip(np.minimum(positions-i[0]+8,i[-1]+8-positions)/8,0,1)
        rate[positions]=np.interp(positions+.5,i,increments)*strength
        if event['kind']=='jump':air[i]=1
    theta=np.r_[0,np.cumsum(rate)]
    inv=Rotation.from_rotvec(np.c_[0*theta,0*theta,-theta]).as_matrix()
    camera=cam.midpoint['centre']*cam.info['metres_per_scene_unit']
    scale=cam.info['metres_per_scene_unit'];ix=np.arange(n)
    D1=diags([-1.,1.],[0,1],shape=(n-1,n));D2=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n))
    D3=diags([-1.,3.,-3.,1.],[0,1,2,3],shape=(n-3,n))
    result=mat.copy();statistics=[]
    for f in (0,1):
        hip=j[:,1+f];knee=j[:,4+f];ankle=j[:,7+f]
        centre=gear[:,f,:3].mean(1)
        ray=unit(centre-camera);basis=(inv@ray[:,:,None]).squeeze(-1)
        co=(inv@(centre-p)[:,:,None]).squeeze(-1)
        curvature=np.linalg.norm(D2@co,axis=1);risk=np.r_[0,curvature,0]
        risk=gaussian_filter1d(maximum_filter1d(risk,9),2)
        strength=np.clip((risk-.013)/.032,0,1)
        support=np.exp(-.5*(gear[:,f,3:,2].min(1)/.07)**2)
        sigma=.008+strength*(.12-.06*support)
        sigma/=1+2.0*air
        move=coordinate_fit(co,basis,[(D1,.18),(D2,.008),(D3,.0034)],sigma)
        move=gaussian_filter1d(np.clip(move,-.075,.075)*strength,1.35,mode='nearest')
        # Remain on the same ray while respecting both bone lengths. End-on
        # straight legs already reconstructed from adjacent turns keep their reach.
        distance=np.linalg.norm(ankle-hip,axis=1)
        max_len=np.linalg.norm(knee-hip,axis=1)+np.linalg.norm(ankle-knee,axis=1)
        dot=((ankle-hip)*ray).sum(1)
        disc=np.maximum(0,dot**2+np.maximum(max_len-.0003,distance)**2-distance**2)
        accepted=np.clip(move,-dot-np.sqrt(disc),-dot+np.sqrt(disc))
        factor=np.minimum(1,abs(accepted)/abs(move).clip(1e-8))
        straight=np.clip((distance/max_len-.955)/.040,0,1)
        factor*=1-.88*straight
        move*=minimum_filter1d(factor,5)
        dp=ray*move[:,None];dr=np.zeros_like(dp)
        fixed=end_pose(fn,p,state,f,dp,dr,cam)
        trial=mat.copy()
        for bone,rot in zip((1+f,4+f,7+f),fixed):trial[:,bone]=rot
        trial_pose=evaluate_fk(p,trial,pack,mount)
        mid_knee=trial_pose[0][:,4+f]
        _,J=cam.with_jacobian(knee[:,None]/scale,ix)
        knee_px=np.linalg.norm((J[:,0]@(mid_knee-knee)[:,:,None]).squeeze(-1)/scale,axis=1)
        dp*=minimum_filter1d(np.minimum(1.,4./knee_px.clip(.01)),7)[:,None]
        fixed=end_pose(fn,p,state,f,dp,dr,cam);use=np.linalg.norm(dp,axis=1)>.0001
        for bone,rot in zip((1+f,4+f,7+f),fixed):result[use,bone]=rot[use]
        statistics.append(dict(frames=int(use.sum()),maximum_depth_correction_m=float(np.linalg.norm(dp,axis=1).max())))
    # Minimize sudden axial counter-rotation of a bent chain at fixed knee and
    # ankle locations; high-frequency wrist twist is independent of wrist position.
    result=repair(p,result,pack,anatomy_only=True)
    for bone in (20,21):
        q=make_quat(result[:,bone]);speed=2*np.arccos(abs((q[1:]*q[:-1]).sum(1)).clip(0,1))
        w=gaussian_filter1d(maximum_filter1d(np.r_[0,np.clip((speed-.36)/.38,0,1)],7),1.7)
        smooth=unit(gaussian_filter1d(q,1.65,axis=0,mode='nearest'))
        result[:,bone]=quat_matrices(unit(q+(smooth-q)*w[:,None]))
    dest=path.parent/(version+'.npz')
    write_packet(dest,**dict(pack,local_quaternion=make_quat(result)))
    write_packet(path.parent/(version+'_phase.npz'),**phases)
    log(out,'source_preserving_depth_motion',feet=statistics,path=str(dest),sha256=_sha256(dest));return dest
