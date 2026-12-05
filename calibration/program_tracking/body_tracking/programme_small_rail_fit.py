"""Refine a source-aligned rail without changing knee flexion or leg length."""
import numpy as np
from scipy.sparse import diags,eye,kron
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from .action_clip_input import _sha256
from .programme_seed import log,write_packet
from .programme_world_motion import ProgrammeMotion,quat_matrices,make_quat,evaluate_fk
from .programme_world_fit import calibration
from .programme_rail_refinement import block_matrix,differential


def fit(reg,out,path,measured_from,version,*,channels=None):
    rec,pts,shots,cam=calibration(reg);fn=ProgrammeMotion(path);pack=fn.packet;n=len(pts)
    p=pack['pelvis_world_m'];local=quat_matrices(pack['local_quaternion']);scale=cam.info['metres_per_scene_unit']
    joints,R,gear,_=evaluate_fk(p,local,pack,pack['mount_local_m']);result=local.copy()
    native=np.concatenate([_projected(path.with_suffix('')/(s+'.npz')) for s in shots])
    if channels is None:
        files=[(out/'subject_review/named_steel_flow.npz',2.2),(out/'subject_review/spin_steel_flow.npz',1.5)]
        files.extend((measured_from.with_suffix('')/file,w) for file,w in
                     [('steel_appearance.npz',1.35),('source_steel.npz',.50),('source_fragments.npz',.45)])
    else:
        files=channels
    evidence=[]
    for file,weight in files:
        with np.load(file) as z:
            np.testing.assert_array_equal(z['pts'],pts)
            if str(z['source_sha256'])!=rec['source']['sha256']:raise ValueError('Wrong source rail')
            if 'parameter_sha256' in z and str(z['parameter_sha256'])!=_sha256(measured_from):raise ValueError('Rail observation binding')
            evidence.append((z['curve'],z['quality'],weight))
    first=diags([-1.,1.],[0,1],shape=(n-1,n)).tocsr();second=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n)).tocsr()
    third=diags([-1.,3.,-3.,1.],[0,1,2,3],shape=(n-3,n)).tocsr()
    smooth=kron(first.T@first/.0065**2+second.T@second/.0024**2+third.T@third/.0014**2,eye(6))
    ix=np.arange(n)[:,None]
    for foot in (0,1):
        hip,knee,ankle=1+foot,4+foot,7+foot;reach=joints[:,ankle]-joints[:,hip]
        lever=gear[:,foot,3:]-joints[:,ankle,None]
        J=cam.with_jacobian(gear[:,foot,3:]/scale,np.arange(n))[1]/scale
        # Variables have distance units; rotate the entire leg about its hip
        # and independently rotate the boot about its ankle. Neither operation
        # has a singularity when the knee reaches full extension.
        hipJ=differential(reach)[:,:,3:]*(.14/.8)
        bootJ=differential(lever)[:,:,:,3:]
        G=np.concatenate((np.broadcast_to(hipJ[:,None],bootJ.shape),bootJ),axis=3)
        imageJ=J@G;original=native[:,foot,3:];x=np.zeros((n,6))
        for _ in range(5):
            prediction=original+(imageJ@x[:,None,:,None]).squeeze(-1)
            h=np.broadcast_to(np.diag([1/.012**2]*3+[1/.010**2]*3),(n,6,6)).copy();rhs=np.zeros((n,6))
            for curve,quality,precision in evidence:
                data=curve[:,foot];seg=prediction[:,1:]-prediction[:,:2]
                difference=data[:,:,None]-prediction[:,None,:2]
                f=(difference*seg[:,None]).sum(3)/np.maximum(.01,(seg**2).sum(2)[:,None])
                f=f.clip(0,1);res=difference-f[:,:,:,None]*seg[:,None]
                choice=(res**2).sum(3).argmin(2);k=np.arange(data.shape[1])[None];alpha=f[ix,k,choice]
                nearest=res[ix,k,choice];unit=seg[ix,choice]/np.linalg.norm(seg[ix,choice],axis=2,keepdims=True).clip(.01)
                normal=np.stack((-unit[:,:,1],unit[:,:,0]),2)
                jac=imageJ[ix,choice]*(1-alpha[:,:,None,None])+imageJ[ix,choice+1]*alpha[:,:,None,None]
                j=(normal[:,:,None]@jac).squeeze(2);r=(normal*nearest).sum(2)
                # Large jumps to another white boot, barrier or reflection
                # provide no support for a small material adjustment.
                distance=np.linalg.norm(nearest,axis=2)
                w=quality[:,foot,None]*precision**2/data.shape[1]*np.exp(-.5*(distance/11.)**2)/np.maximum(1,abs(r)/4.)
                h+=np.einsum('nka,nkb,nk->nab',j,j,w)
                rhs+=np.einsum('nka,nk->na',j,w*(r+(j*x[:,None]).sum(2)))
            proposal=spsolve((block_matrix(h)+smooth).tocsc(),rhs.ravel()).reshape(n,6)
            for section,limit in [(slice(0,3),.018),(slice(3,6),.009)]:
                part=proposal[:,section];part*=np.minimum(1.,limit/np.linalg.norm(part,axis=1).clip(.00001))[:,None]
            x=.20*x+.80*proposal
        leg_r=Rotation.from_rotvec(x[:,:3]/.8).as_matrix();boot_r=Rotation.from_rotvec(x[:,3:]/.14).as_matrix()
        result[:,hip]=R[:,0].transpose(0,2,1)@leg_r@R[:,hip]
        result[:,ankle]=(leg_r@R[:,knee]).transpose(0,2,1)@boot_r@R[:,ankle]
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(pack,local_quaternion=make_quat(result)))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'smooth_material_normal_fit',path=str(dest),sha256=_sha256(dest));return dest


def _projected(file):
    with np.load(file) as z:return z['skate6_uv']
