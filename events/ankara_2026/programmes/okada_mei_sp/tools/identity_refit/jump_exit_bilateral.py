"""Continuous bilateral thigh placement with an unchanged landing blade.

The right knee pole can swivel about the support hip-ankle line. This changes
the orientation of the proximal thigh skin without moving the support ankle
or any point of the right rigid skate. Intersections are constrained on the
current, bilaterally skinned SMPL-X model and both actual skate surfaces.
"""
from pathlib import Path
import shutil
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
from calibration.program_tracking.body_tracking.programme_anatomy import skin_assignment
from calibration.program_tracking.body_tracking.selected_surface_linearization import SelectedSurfaceLinearization
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from jump_exit_surface import log
from jump_exit_clearance import margin
from jump_exit_refit import EXITS,BASE,fade,continuous_quats,rotate_np
from joint_source_objective import tensor as T,matrix,qexp
from visual_body_controls import Projection,rotate,robust
from review_jump_exit import intersections
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK,write,read_json,digest

SEED=WORK/'jump_exits'
OUT=WORK/'opening_replay'
JOINTS=np.array([1,4,7,2,5,8])
CHAIN=np.array([1,4,7,10,2,5,8,11])


class Legs:
    def __init__(self,m,t):
        ref=m.ref;mesh=ref.binding.surface;scale=mesh.body.scale*ref.binding.ratio
        st=fk_state(ref,ref.at(t-m.start),np.zeros((len(t),69)))
        labels=skin_assignment(mesh);ids=np.flatnonzero(np.isin(labels,CHAIN))
        self.labels=labels[ids];self.n=len(ids)
        self.faces=[np.searchsorted(ids,mesh.faces[np.isin(labels[mesh.faces],group).all(1)]) for group in (CHAIN[:4],CHAIN[4:])]
        lin=SelectedSurfaceLinearization(mesh,st['native'],st['frames'],ids,hand_local_R=st.get('hand_local_R'))
        root=st['Q'];self.root=T(root);self.P=T(st['P']*ref.binding.ratio)
        J=(st['native_world']-st['P'][:,None])*ref.binding.ratio
        G=root[:,None]@st['frames'];self.J=T(J);self.G=T(G);self.loc=T(st['local_R'][:,JOINTS-1])
        self.posed=T(lin._posed*scale);self.rest=T(mesh.body.J*scale);self.weights=T(mesh.weights[ids][:,CHAIN].T)
        pd=mesh.posedirs.reshape(54,9,-1,3)[JOINTS-1][:,:,ids];self.pd=T(pd.reshape(54,-1)*scale)
        self.fixedR=T(root[:,None]@lin._blend_R)-torch.einsum('njab,jv->nvab',self.G[:,CHAIN],self.weights)
        self.fixed=T(rotate_np(root[:,None],lin.samples)*ref.binding.ratio)-self.dynamic(self.posed,self.G[:,CHAIN],self.J[:,CHAIN])
        self.toe_local=self.G[:,[7,8]].transpose(-1,-2)@self.G[:,[10,11]]
        q=m(t,surface=True)
        both=np.concatenate([q['shoe_lower_m'],q['shoe_upper_m']],2)-st['P'][:,None,None]*ref.binding.ratio
        self.skate=T(both);count=both.shape[2]
        sf=np.concatenate([q['shoe_lower_faces'],q['shoe_upper_faces']+q['shoe_lower_m'].shape[2]])
        self.faces.extend([sf+self.n,sf+self.n+count]);self.labels=np.r_[self.labels,np.full(count,7),np.full(count,8)]
        self.shoeLocal=rotate(self.G[:,[7,8],None].transpose(-1,-2),self.skate-self.J[:,[7,8],None])
        self.axis=torch.nn.functional.normalize(self.J[:,8]-self.J[:,2],dim=-1)
        self.thigh_axis=torch.nn.functional.normalize(self.rest[5]-self.rest[2],dim=-1)

    def dynamic(self,posed,G,J):
        val=0
        for j,idx in enumerate(CHAIN):
            val=val+self.weights[j,:,None]*(rotate(G[:,j,None],posed-self.rest[idx])+J[:,j,None])
        return val

    def geometry(self,controls,full=True):
        a=controls
        # Left hip and hinge, plus a small spin of the shoe around its ankle.
        lhip=self.loc[:,0]@matrix(qexp(a[:,:3]));gh=self.root@lhip
        dx=torch.stack([a[:,3],a[:,3]*0,a[:,3]*0],1);lk=self.loc[:,1]@matrix(qexp(dx));gk=gh@lk
        ga=self.G[:,7]@matrix(qexp(a[:,4:7]))
        leftK=self.J[:,1]+rotate(gh,self.rest[4]-self.rest[1]);leftA=leftK+rotate(gk,self.rest[7]-self.rest[4])
        # Right swivel and small long-axis adjustment keep toe, heel and ankle
        # fixed. The right hinge plane is evaluated explicitly in the loss.
        swivel=matrix(qexp(self.axis*a[:,7:8]))
        rgh=swivel@self.G[:,2]@matrix(qexp(self.thigh_axis*a[:,8:9]))
        rgk=swivel@self.G[:,5];rga=self.G[:,8]
        rightK=self.J[:,2]+rotate(swivel,self.J[:,5]-self.J[:,2])
        rightA=self.J[:,8]
        G=torch.stack([gh,gk,ga,ga@self.toe_local[:,0],rgh,rgk,rga,rga@self.toe_local[:,1]],1)
        J=torch.stack([self.J[:,1],leftK,leftA,leftA+rotate(ga,self.rest[10]-self.rest[7]),
            self.J[:,2],rightK,rightA,self.J[:,11]],1)
        loc=torch.stack([lhip,lk,gk.transpose(-1,-2)@ga,self.root.transpose(-1,-2)@rgh,rgh.transpose(-1,-2)@rgk,rgk.transpose(-1,-2)@rga],1)
        if not full:return J,G,loc
        dp=((loc-self.loc).flatten(1)@self.pd).reshape_as(self.posed)
        body=self.fixed+rotate(self.fixedR,dp)+self.dynamic(self.posed+dp,G,J)
        shoes=J[:,[2,6],None]+rotate(G[:,[2,6],None],self.shoeLocal)
        return J,G,loc,torch.cat([body,shoes.flatten(1,2)],1)


def seen_pairs(S,V,J,t,start):
    pairs=set()
    for i in np.flatnonzero(t>=start):
        tri=[V[i,f] for f in S.faces]
        for l,r in ((0,1),(0,3),(2,1),(2,3)):
            a,b=intersections(tri[l],tri[r])
            for f,g in zip(S.faces[l][a],S.faces[r][b]):
                pairs.add((i,*f,*g))
    return pairs


def fit(m,parent,case):
    name,lo,hi,on,ext=case
    hz=150
    t=np.unique(np.r_[np.arange(np.ceil(lo*hz),np.floor(hi*hz)+1)/hz,lo,hi])
    S=Legs(m,t);orig=parent(t,surface=False);cur=m(t,surface=False)
    # Controls are splined rather than selected independently each five ms.
    knots=np.linspace(lo,hi,round((hi-lo)/.023)+1)
    basis=T(CubicSpline(knots,np.eye(len(knots)),bc_type='clamped')(t)*fade(np.minimum(t-lo,hi-t)/.06)[:,None])
    ctrl=torch.nn.Parameter(T(np.zeros((len(knots),9))))
    pr=Projection(m);ix=np.abs(t[:,None]-m.pts[None]/12800.).argmin(1);pr.camera=T(m.camera.midpoint['values'][ix])
    def uv(x):return pr.proj((x+S.P[:,None])/pr.ratio,slice(None))
    mat=lambda q:np.concatenate([q['shoe_nodes_m'][:,0],q['blade_centerline_m'][:,0,::10]],1)
    target=pr.proj(T(mat(orig))/pr.ratio,slice(None)).detach()
    localgear=rotate(S.G[:,7,None].transpose(-1,-2),T(mat(cur))-S.P[:,None]-S.J[:,7,None])
    knee_pixels=uv(S.J[:,[4,5]]).detach()
    pairset=set();indices=None;normals=None
    opt=torch.optim.Adam([ctrl],lr=.019)
    tmask=T(fade((t-on+.035)/.09)*fade((hi-t)/.12))
    contact=on-.04;near=on-.065
    best=None;bscore=None
    oldr=Rotation.from_matrix(S.loc[:,4].cpu().numpy()).as_rotvec()
    for it in range(661):
        val=basis@ctrl
        J,G,loc,V=S.geometry(val)
        if it%30==0:
            verts=V.detach().cpu().numpy();joints=S.J.cpu().numpy().copy();joints[:,CHAIN]=J.detach().cpu().numpy()
            bad=seen_pairs(S,verts,joints,t,near);ntime=len(set(v[0] for v in bad))
            after=sum(1 for i in set(v[0] for v in bad) if t[i]>=on-1e-6)
            d=val.detach().cpu().numpy()
            err=float((uv(J[:,2:3]+rotate(G[:,2,None],localgear))-target).norm(dim=-1).median().detach())
            score=(after,ntime,len(bad),err)
            if bscore is None or score<bscore:best=loc.detach().cpu().numpy().copy();bscore=score
            log('bilateral skin',jump=name,iteration=it,collision_times_after_landing=after,collision_times_in_release=ntime,
                contacts=len(bad),median_source_shoe_px=err)
            if not bad and it>=180:break
            if bad:
                pairset|=bad
                items=np.array(sorted(pairset));indices=torch.as_tensor(items,device='cuda');i=items[:,0];fl=items[:,1:4];fr=items[:,4:7]
                # Surface triangle normals are used only when their support
                # points are on opposite-facing walls. Otherwise the local
                # limb centres supply the direction for the first separation.
                u=verts[i[:,None],fl];v=verts[i[:,None],fr];c=.5*(u.mean(1)+v.mean(1));Q=S.root.cpu().numpy()[i]
                def centre(faces):
                    group=np.median(S.labels[faces],1).astype(int);nxt=np.array([{1:4,2:5,4:7,5:8}.get(j,j) for j in group])
                    a=joints[i,group];b=joints[i,nxt]-a
                    return a+b*np.clip(((c-a)*b).sum(1)/(b*b).sum(1).clip(1.e-12),0,1)[:,None]
                delta=centre(fl)-centre(fr);dl=np.linalg.norm(delta,axis=1)
                delta=np.where((dl<.02)[:,None],Q[:,:,0],delta/dl.clip(.001)[:,None])
                proximal=(np.median(S.labels[fl],1)==1)&(np.median(S.labels[fr],1)==2)&(np.linalg.norm(c-joints[i,1],axis=1)<.17)
                delta[proximal]=Q[proximal,:,0]
                normals=T(delta)
        e=uv(J[:,2:3]+rotate(G[:,2,None],localgear))-target
        L=4*robust(e,7).mean()+.8*robust(uv(J[:,[1,5]])-knee_pixels,10).mean()
        L+=170*val.square().mean()+800*(ctrl[1:]-ctrl[:-1]).square().mean()+2400*(ctrl[2:]-2*ctrl[1:-1]+ctrl[:-2]).square().mean()
        # Off-axis rotation at the right knee and extreme rotation at either
        # ankle have a cost; the support ankle location is exact by construction.
        L+=160*val[:,8].square().mean()
        bend=torch.atan2(loc[:,1,2,1],loc[:,1,2,2])
        L+=13000*(tmask*torch.relu(.04-bend).square()).mean()+650*(tmask*torch.relu(bend-.42).square()).mean()
        L+=180*torch.relu(.80-loc[:,[2,5]].diagonal(dim1=-2,dim2=-1).sum(-1)).square().mean()
        # Damp native left-foot impulses without damping true skating travel.
        delta=J[2:,2]-2*J[1:-1,2]+J[:-2,2]
        L+=250000*delta.square().mean()
        if indices is not None:
            i=indices[:,:1];l=V[i,indices[:,1:4]];r=V[i,indices[:,4:7]]
            sep=margin(l,r)
            # A separating axis may change as a thigh slides around its
            # neighbour. Do not enforce a stale plane on clear surfaces.
            w=torch.sigmoid((.0015-sep.detach())*2600.)
            signed=(l*normals[:,None]).sum(-1).amin(1)-(r*normals[:,None]).sum(-1).amax(1)
            use=torch.relu(.004-signed)*w
            bytime=torch.zeros(len(t),device='cuda').scatter_reduce(0,indices[:,0],use,reduce='amax')
            small=torch.relu(.002-sep)
            hit=torch.zeros(len(t),device='cuda').scatter_reduce(0,indices[:,0],small,reduce='amax')
            L+=1700000*bytime.square().mean()+14000000*hit.square().mean()+45000*bytime.max().square()
        opt.zero_grad();L.backward();opt.step()
        if it in (230,400,520,600):
            for pg in opt.param_groups:pg['lr']*=.58
    saved=continuous_quats(best);d1=[]
    for stamp,anchor in [(lo,saved[0]),(hi,saved[-1])]:
        h=2e-5;q=continuous_quats(parent(np.array([stamp-h,stamp+h]),surface=False)['body_local_rotation'][:,JOINTS-1])
        q*=np.where((q*anchor).sum(-1)>=0,1.,-1.)[...,None];d1.append((q[1]-q[0])/(2*h))
    return t-m.start,saved,d1


def run():
    OUT.mkdir(exist_ok=True);log('bilateral stage',base=digest(SEED/'candidate.npz'))
    m=ProgrammeMotion(SEED);orig=ProgrammeMotion(BASE);times=[];qs=[];ds=[];off=[0]
    for case in EXITS:
        t,q,d=fit(m,orig,case);np.savez(OUT/(case[0]+'_control.npz'),t=t,q=q,dq=d)
        times.extend(t);qs.extend(q);ds.append(d);off.append(len(times))
    info=read_json(SEED/'fit_summary.json');note=info['jump_exit_refit']
    note.update(clearance_method=digest(Path(__file__)),physical_joints=JOINTS.tolist(),clearance_seed=digest(SEED/'candidate.npz'))
    data=read_json(BASE/'source.json');data['single_programme_joint_trajectory']=info
    write(OUT/'source.json',data);write(OUT/'fit_summary.json',info)
    for name in ['candidate','trajectory']:
        with np.load(SEED/(name+'.npz')) as z:p=dict(z)
        p.update(csk_exit_seconds=times,csk_exit_offsets=off,csk_exit_quat=qs,csk_exit_quat_d1=ds,csk_exit_joints=JOINTS)
        p['source_evidence_sha256' if name=='candidate' else 'candidate_sha256']=digest(OUT/('source.json' if name=='candidate' else 'candidate.npz'))
        tmp=OUT/(name+'.pending.npz');np.savez_compressed(tmp,**p);tmp.replace(OUT/(name+'.npz'))
    for name in ('modes.npz','visible_observations.npz','QUERY_POSE.cmd'):shutil.copyfile(BASE/name,OUT/name)
    log('bilateral saved',model=digest(OUT/'candidate.npz'))


if __name__=='__main__':run()
