"""Refit large horizontal mass accelerations against the frozen camera and filmed glide direction."""
import clarabel
import numpy as np
from scipy import sparse
from scipy.interpolate import CubicHermiteSpline

from .action_clip_input import _sha256
from .programme_mass_height import synchronize_native_root
from .programme_runner_film import plane_basis,glide_windows
from .programme_seed import write_packet,log
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion


def fit(reg,out,path,config,files,dest):
    m=ProgrammeMotion(path);p=m.packet;t=m.times;rec,_,_,camera=calibration(reg)
    if config['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong film for mass constraints')
    pos=p['mass_plane_position_m'];vel=p['mass_plane_velocity_m_s'];base=CubicHermiteSpline(t,pos,vel)
    dt=float(np.median(np.diff(t)));u=t[:-1,None]+np.diff(t)[:,None]*[1e-7,1-1e-7]
    start,end=config['stance_start_end_s']
    reviewed=config['mass_acceleration_review_s']
    high=np.linalg.norm(base(u,2),axis=2).max(1)>16.
    active=np.logical_or.reduce([(t[:-1]>=a)&(t[:-1]<=b) for a,b in reviewed])
    ids=np.flatnonzero(high&active);windows=[]
    for group in np.split(ids,np.flatnonzero(np.diff(ids)>48)+1):
        if not len(group):continue
        windows.append((max(start,t[group[0]]-.68),min(end,t[group[-1]]+.70)))
    import json
    flight=json.loads((reg.parent/config['jump_file']).read_text(encoding='utf8'))
    flights=[(r['off'][1],r['on'][0]) for r in flight['flights']]+[config['split_flight_s']]
    glides=glide_windows(reg,config);scale=camera.info['metres_per_scene_unit'];summary=[]
    for a,b in windows:
        for off,on in flights:
            if off<a<on:a=on
            if off<b<on:b=off
        valid=np.flatnonzero((t>=a-1e-8)&(t<=b+1e-8));tt=t[valid]
        first,last=tt[[0,-1]];B,D,A=plane_basis(tt,[(first,last)],flights,dt);k=B.shape[1]
        if not k:continue
        state=m(tt);nodes=np.concatenate((state['joints'][:,[0,15,20,21]],state['skates'][:,:,4]),1)
        _,J=camera.with_jacobian(nodes/scale,valid);J=J[:,:,:,:2]/scale
        lengths=np.linalg.norm(base(u[valid[:-1]],2),axis=2)
        acc0=base(u[valid[:-1]],2).reshape(-1,2)
        design=np.stack((A[:-1],A[1:]),1).reshape(-1,k)
        # A vector norm is convex on a segment; binding both ends bounds the
        # entire cubic Hermite interval. The positive slack retains feasibility.
        identity=np.eye(2)
        block=np.einsum('nk,ij->nijk',B,identity).transpose(0,1,3,2).reshape(len(B),2,2*k)
        deriv=np.einsum('nk,ij->nijk',D,identity).transpose(0,1,3,2).reshape(len(B),2,2*k)
        aj=np.einsum('nk,ij->nijk',design,identity).transpose(0,1,3,2).reshape(len(design),2,2*k)
        proj=np.einsum('nfij,njk->nfik',J,block).reshape(-1,2*k)
        obs=[proj/3.0,block.reshape(-1,2*k)/.095,deriv.reshape(-1,2*k)/.48,aj.reshape(-1,2*k)/7.]
        for lo,hi,side in glides:
            on=(tt>=lo-1e-8)&(tt<=hi+1e-8)
            if not on.any():continue
            vec=state['skates'][on,side,5,:2]-state['skates'][on,side,3,:2]
            vec/=np.linalg.norm(vec,axis=1,keepdims=True).clip(.01)
            perp=np.column_stack((-vec[:,1],vec[:,0]))
            obs.append(np.einsum('ni,nik->nk',perp,deriv[on])/.11)
        des=np.vstack(obs);gram=des.T@des/len(tt)
        base_q=np.r_[np.zeros(2*k),.01];P=sparse.block_diag((sparse.csc_matrix(gram),sparse.csc_matrix([[160.]])),format='csc')
        constraints=[];rhs=[];cones=[]
        for j in range(len(aj)):
            block_cone=np.zeros((3,2*k+1));block_cone[0,-1]=-1;block_cone[1:,:-1]=-aj[j]
            constraints.append(block_cone);rhs.extend([15.5,*acc0[j]]);cones.append(clarabel.SecondOrderConeT(3))
        bounds=np.zeros((1,2*k+1));bounds[0,-1]=-1;constraints.append(bounds);rhs.append(0.);cones.append(clarabel.NonnegativeConeT(1))
        settings=clarabel.DefaultSettings();settings.verbose=False
        sol=clarabel.DefaultSolver(sparse.triu(P,format='csc'),base_q,sparse.csc_matrix(np.vstack(constraints)),np.asarray(rhs),cones,settings).solve()
        if str(sol.status) not in ('Solved','AlmostSolved'):raise ValueError('Mass constraint '+str(sol.status))
        x=np.array(sol.x[:-1]).reshape(k,2)
        pos[valid]+=B@x;vel[valid]+=D@x
        summary.append(dict(range_s=[first,last],before_m_s2=float(lengths.max()),after_m_s2=float(np.linalg.norm(acc0+design@x,axis=1).max()),max_shift_m=float(np.linalg.norm(B@x,axis=1).max())))
    synchronize_native_root(p)
    for name,file in files.items():p[name]=_sha256(file)
    write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as ph:write_packet(dest.with_name(dest.stem+'_phase.npz'),**dict(ph))
    log(out,'source_glide_mass_acceleration',path=str(dest),parent=_sha256(path),windows=summary)
    return summary

