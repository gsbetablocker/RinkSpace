"""Correct support-phase mass acceleration without moving the sampled planted feet."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye,hstack,vstack

from .action_clip_input import _sha256
from .programme_gravity import translation_matrices
from .programme_mass_height import synchronize_native_root
from .programme_seed import write_packet,log
from .programme_world_motion import ProgrammeMotion


def repair(out,path,version):
    m=ProgrammeMotion(path);p=dict(m.packet);synchronize_native_root(p);m=ProgrammeMotion(p);t=m.times
    fractions=np.r_[1e-7,np.arange(1,48)/48,1-1e-7]
    first,last=np.searchsorted(p['pts'],p['mass_height_pts'][[0,-1]])
    hold=np.searchsorted(p['pts'],int(p['fixed_pose_from_pts']))
    updates={k:p[k].copy() for k in ('pelvis_velocity_offset_m_s','pelvis_midpoint_offset_m','pelvis_quarter_offset_m')}
    root=p['pelvis_world_m'].copy();changes=[]
    for begin,end in [(0,first),(last,hold)]:
        ii=np.arange(begin,end);ts=t[ii,None]+np.diff(t)[ii,None]*fractions;flat=ts.ravel()
        az=np.concatenate([m.com_acceleration(flat[k:k+256])[:,2] for k in range(0,len(flat),256)]).reshape(ts.shape)
        fail=np.flatnonzero(az.min(1)<-9.79)
        for group in np.split(fail,np.flatnonzero(np.diff(fail)>25)+1):
            if not len(group):continue
            lo=max(0,int(group[0])-12);hi=min(len(ii)-1,int(group[-1])+12)
            rows=np.arange(begin+lo,begin+hi+2);num=len(rows)-1;n=len(rows);raw=az[lo:hi+1].ravel()
            P,A=translation_matrices(t[rows],fractions,quarters=True)
            k=P.shape[1];I=eye(k,format='csr')
            def one(matrix):return hstack((matrix,0*matrix),format='csr')
            mat=vstack([one(-A),one(A),one(P),one(-P),hstack((I,-I)),hstack((-I,-I))],format='csr')
            rhs=np.r_[raw+9.76,np.maximum(27.,raw)-raw,np.full(2*len(raw),.0009),np.zeros(2*k)]
            bounds=[(0,0)]*n+[(-.3,.3)]*n+[(-.001,.001)]*(3*num)
            bounds[n]=bounds[2*n-1]=(0,0)
            objective=np.r_[np.zeros(k),np.full(n,100.),np.full(n,.14),np.full(3*num,3.)]
            for allow in (0.,.00036,.0008):
                if allow:
                    for z in range(1,n-1):bounds[z]=(-allow,allow)
                result=linprog(objective,A_ub=mat,b_ub=rhs,bounds=bounds+[(0,None)]*k,method='highs')
                if result.success:break
            if not result.success:raise ValueError('Held pose acceleration correction failed at '+str(t[rows[[0,-1]]]))
            x=result.x[:k];dp=np.zeros(len(t));dp[rows]=x[:n];root[:,2]+=dp
            updates['pelvis_velocity_offset_m_s'][:,2]-=np.gradient(dp,t,edge_order=2)
            updates['pelvis_velocity_offset_m_s'][rows,2]+=x[n:2*n]
            updates['pelvis_midpoint_offset_m'][rows[:-1],2]+=x[2*n:2*n+num]
            updates['pelvis_quarter_offset_m'][rows[:-1],:,2]+=x[2*n+num:].reshape(2,num).T
            changes.append(dict(source_s=t[rows[[0,-1]]].tolist(),before=float(raw.min()),after=float((raw+A@x).min()),max_height_mm=float(np.abs(P@x).max()*1000)))
    p.update(updates);p['pelvis_world_m']=root
    dest=path.with_name(version+'.npz');write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as arc:write_packet(dest.with_name(version+'_phase.npz'),**dict(arc))
    log(out,'subframe_load_in_filmed_holds',path=str(dest),parent=_sha256(path),windows=changes)
    return dest

