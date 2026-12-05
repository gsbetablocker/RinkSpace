"""Fit the two rigid instep profiles to the posed foot inside each measured skate."""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
from .action_clip_input import _sha256
from .programme_arm_surface_route import ArmSurface
from .programme_mass_height import synchronize_native_root
from .programme_seed import write_packet,log
from .programme_world_motion import ProgrammeMotion,quat_matrices,evaluate_fk


def fit(out,path,reference,version):
    m=ProgrammeMotion(path);p=dict(m.packet);q=p['local_quaternion'].copy();prior=ProgrammeMotion(reference)
    for side in (0,1):
        # Internal toe rotations are invisible inside stiff leather. Use one
        # representative orientation from the anatomically seated reference.
        toe=10+side;mean=Rotation.from_quat(prior.packet['local_quaternion'][:,toe]).mean().as_quat()
        if mean@q[0,toe]<0:mean=-mean
        q[:,toe]=mean
    p['local_quaternion']=q;synchronize_native_root(p)
    mesh=ArmSurface(p);owner=mesh.weights.argmax(1).cpu().numpy()
    local=quat_matrices(q);root=p['pelvis_world_m'];j,r,_,_=evaluate_fk(root,local,p,p['mount_local_m'])
    shells=p['boot_shell_local_m'].copy();summary=[]
    for side in (0,1):
        foot=np.flatnonzero(np.isin(owner,[7+side,10+side]));sag=[]
        ankle=j[:,7+side];axes=r[:,7+side]
        for start in range(0,len(q),128):
            ix=np.arange(start,min(start+128,len(q)));skin=mesh.vertices(root[ix],local[ix],foot)
            rel=np.einsum('nij,nvi->nvj',axes[ix],skin-ankle[ix,None])
            sag.extend(rel[:,:,1:])
        sole=np.concatenate(sag,axis=0);profile=shells[side,:7,1:].copy();initial=profile.copy()
        actual=ankle[:,None,2]+np.einsum('nj,kj->nk',axes[:,2],shells[side]);minimum=actual.min(1)
        # Front toe roof, instep bend and tongue. Leave the runner, sole,
        # longitudinal boot length and rear cuff at the filmed positions.
        variables=[(2,0),(3,0),(3,1),(4,0),(4,1)]
        for iteration in range(4):
            A=[];rhs=[]
            for a,b in ((2,3),(3,4)):
                use=(sole[:,1]>=profile[b,1])&(sole[:,1]<=profile[a,1])
                pts=sole[use];vec=profile[b]-profile[a];normal=np.array([-vec[1],vec[0]])/np.linalg.norm(vec)
                along=np.clip(((pts-profile[a])@vec)/(vec@vec),0,1);excess=(pts-profile[a])@normal+.00020
                violated=np.where(excess>.0001)[0]
                if not len(violated):continue
                # Retain the largest observed deficit in each piece of the
                # edge. The next pass re-evaluates all native foot vertices.
                for group in np.unique((along[violated]*32).astype(int)):
                    idx=violated[(along[violated]*32).astype(int)==group];i=idx[excess[idx].argmax()]
                    A.append([normal[axis]*((1-along[i])*(node==a)+along[i]*(node==b)) for node,axis in variables]);rhs.append(excess[i])
            if not A:break
            K=len(variables);M=len(A)
            A=np.array(A);rhs=np.asarray(rhs)
            # Fit in millimetres. Allow a residual only if the photographed
            # leather already carries load on the ice in that direction.
            matrix=[np.c_[-A,-np.eye(M)]];upper=[-1000*rhs]
            for node in (2,3,4):
                for wall in (node,node+7):
                    near=np.where(actual[:,wall]<.030)[0]
                    if not len(near):continue
                    mat=np.column_stack([axes[near,2,1+axis]*float(node==v) for v,axis in variables])
                    gap=actual[near,wall]-np.minimum(-.0003,minimum[near]-.0001)
                    remaining=gap+mat@np.array([profile[v,a]-initial[v,a] for v,a in variables])
                    matrix.append(np.c_[-mat,np.zeros((len(near),M))]);upper.append(1000*remaining)
            result=linprog(np.r_[[1.,1.,1.2,1.3,1.5],np.full(M,60.)],A_ub=np.vstack(matrix),b_ub=np.concatenate(upper),
                           bounds=[(0,max(0.,16.-1000*(profile[v,a]-initial[v,a]))) for v,a in variables]+[(0,None)]*M,method='highs')
            if not result.success:raise ValueError('No physical boot profile')
            if result.x[:K].max()<.01:break
            for (v,a),dx in zip(variables,result.x[:K]):profile[v,a]+=dx/1000
        shells[side,:7,1:]=profile;shells[side,7:,1:]=profile
        summary.append(dict(side=side,instep_changes_mm=((profile-initial)*1000).tolist()))
    p.update(boot_shell_local_m=shells,internal_foot_reference_sha256=_sha256(reference),instep_pose_parent_sha256=_sha256(path))
    dest=path.with_name(version+'.npz');write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'rigid_instep_on_shaped_material',path=str(dest),parent=_sha256(path),geometry=summary)
    return dest

