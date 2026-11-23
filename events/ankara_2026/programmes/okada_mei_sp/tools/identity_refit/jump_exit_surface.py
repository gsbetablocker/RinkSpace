"""Resolve landing intersections on the actual posed SMPL-X and skate triangles."""
from pathlib import Path
import shutil
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from calibration.program_tracking.body_tracking.programme_anatomy import skin_assignment
from calibration.program_tracking.body_tracking.selected_surface_linearization import SelectedSurfaceLinearization
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from calibration.program_tracking.body_tracking.programme_anatomy import hinge_angles
from jump_exit_refit import BASE,OUT as FIRST,EXITS,IDS,fade,continuous_quats,rotate_np
from joint_source_objective import tensor as T, matrix,qexp
from query_single_motion import ProgrammeMotion
from review_jump_exit import intersections
from runner_image_review import WORK,digest,read_json,write
from visual_body_controls import Projection,rotate,robust
import json

OUT=WORK/'jump_exits'


def log(phase,**fields):
    data=json.dumps(dict(phase=phase,**fields))
    print(data,flush=True)
    with (FIRST/'fit.jsonl').open('a',encoding='utf8') as f:f.write(data+'\n')


class Surface:
    def __init__(self,m,t):
        r=m.ref;mesh=r.binding.surface;self.ratio=r.binding.ratio
        self.scale=mesh.body.scale*self.ratio
        st=fk_state(r,r.at(t-m.start),np.zeros((len(t),69)))
        label=skin_assignment(mesh);ids=np.flatnonzero(np.isin(label,[1,2,4,5,7,8,10,11]))
        self.label=label[ids]
        faces=mesh.faces
        self.faces=[np.searchsorted(ids,faces[np.isin(label[faces],group).all(1)]) for group in ([1,4,7,10],[2,5,8,11])]
        lin=SelectedSurfaceLinearization(mesh,st['native'],st['frames'],ids,hand_local_R=st.get('hand_local_R'))
        self.posed=T(lin._posed*self.scale);self.rest=T(mesh.body.J*self.scale)
        jj=[1,4,7,10];self.weights=T(mesh.weights[ids][:,jj].T)
        pd=mesh.posedirs.reshape(54,9,-1,3)[np.array(IDS)-1][:,:,ids]
        self.basis=T(pd.reshape(27,-1)*self.scale)
        root=st['Q'];self.root=T(root);self.P=T(st['P']*self.ratio)
        J=(st['native_world']-st['P'][:,None])*self.ratio
        G=root[:,None]@st['frames']
        self.J=T(J);self.G=T(G);self.base=T(st['local_R'][:,np.array(IDS)-1])
        fixed=T(root[:,None]@lin._blend_R)
        self.constant_R=fixed-torch.einsum('njab,jv->nvab',self.G[:,jj],self.weights)
        old=T(rotate_np(root[:,None],lin.samples)*self.ratio)
        self.constant=old-self.dynamic(self.posed,self.G[:,jj],self.J[:,jj])
        template=r.binding.packet()['template']
        q=m(t,surface=True);part=[q['shoe_lower_m'],q['shoe_upper_m']]
        self.skate=T(np.concatenate(part,2)-st['P'][:,None,None]*self.ratio)
        self.skate_faces=np.concatenate([q['shoe_lower_faces'],q['shoe_upper_faces']+part[0].shape[2]])
        self.left_in_ankle=rotate(self.G[:,7,None].transpose(-1,-2),self.skate[:,0]-self.J[:,7,None])
        self.faces.extend([self.skate_faces,self.skate_faces])
        self.nskin=len(ids);self.nskate=self.skate.shape[2];self.label=np.r_[self.label,np.full(self.nskate,7),np.full(self.nskate,8)]
        self.faces[2]=self.faces[2]+self.nskin;self.faces[3]=self.faces[3]+self.nskin+self.nskate
        self.native_shoe_upper=part[1].shape[2]
        # Upper deformation is small and verified on the independently evaluated
        # final model. The rigid lower skate uses the exact template here.
        self.bone1=self.rest[4]-self.rest[1];self.bone2=self.rest[7]-self.rest[4]
        self.toe=self.rest[10]-self.rest[7]
        self.toe_local=self.G[:,7].transpose(-1,-2)@self.G[:,10]
        self.old=old

    def dynamic(self,posed,G,J):
        value=0
        for j,idx in enumerate([1,4,7,10]):
            value=value+self.weights[j,:,None]*(rotate(G[:,j,None],posed-self.rest[idx])+J[:,j,None])
        return value

    def geometry(self,rot,full=True):
        root=self.G[:,0];hip=self.J[:,1];gh=root@rot[:,0];k=hip+rotate(gh,self.bone1)
        gk=gh@rot[:,1];a=k+rotate(gk,self.bone2);ga=gk@rot[:,2]
        J=torch.stack([hip,k,a,a+rotate(ga,self.toe)],1)
        G=torch.stack([gh,gk,ga,ga@self.toe_local],1)
        if not full:return J,G
        dp=((rot-self.base).flatten(1)@self.basis).reshape_as(self.posed)
        skin=self.constant+rotate(self.constant_R,dp)+self.dynamic(self.posed+dp,G,J)
        boot=a[:,None]+rotate(ga[:,None],self.left_in_ankle)
        return J,G,torch.cat([skin,boot,self.skate[:,1]],1)

    def contacts(self,points,J,Q,t,on):
        out={}
        for i,(vertices,pose) in enumerate(zip(points,J)):
            # Let the patch meet the previously registered motion before release.
            if t[i]<on-.078:continue
            tris=[vertices[f] for f in self.faces]
            for l,r in ((0,1),(0,3),(2,1),(2,3)):
                li,ri=intersections(tris[l],tris[r])
                if not len(li):continue
                fl=self.faces[l][li];fr=self.faces[r][ri]
                for fa,fb in zip(fl,fr):
                    j=int(np.median(self.label[fa]));j2=int(np.median(self.label[fb]))
                    c=vertices[np.r_[fa,fb]].mean(0)
                    if j==1 and j2==2 and np.linalg.norm(c-pose[1])<.19:
                        n=Q[i,:,0].copy()
                    else:
                        def centre(j):
                            parent={1:4,2:5,4:7,5:8}.get(j)
                            if parent is None:return pose[j]
                            u=pose[parent]-pose[j];return pose[j]+u*np.clip((c-pose[j])@u/(u@u),0,1)
                        n=centre(j)-centre(j2)
                        if np.linalg.norm(n)<.025:n=Q[i,:,0]*.5+Q[i,:,2]
                    n=n/np.linalg.norm(n)
                    out[(i,*fa,*fb)]=n
        return out


def fit(m,original,case):
    name,lo,hi,on,extended=case
    t=np.arange(round(lo*100),round(hi*100)+1)/100.
    S=Surface(m,t);parent=original(t,surface=False);prior=m(t,surface=False)
    R0=S.base;assert (S.geometry(R0)[2][:,:S.nskin]-S.old).abs().max()<3e-5
    pr=Projection(m);mididx=np.abs(t[:,None]-m.pts[None]/12800.).argmin(1);pr.camera=T(m.camera.midpoint['values'][mididx])
    orig_gear=T(np.concatenate([parent['shoe_nodes_m'][:,0],parent['blade_centerline_m'][:,0,::10]],axis=1))
    target_uv=pr.proj(orig_gear/pr.ratio,slice(None)).detach()
    material=T(rotate_np(prior['boot_rotation'][:,0,None].transpose(0,1,3,2),
        np.concatenate([prior['shoe_nodes_m'][:,0],prior['blade_centerline_m'][:,0,::10]],1)-prior['boot_origin_m'][:,0,None]))
    mount=S.G[:,7].transpose(-1,-2)@T(prior['boot_rotation'][:,0])
    shift=rotate(S.G[:,7].transpose(-1,-2),T(prior['boot_origin_m'][:,0])-S.P-S.J[:,7])
    delta=torch.nn.Parameter(T(np.zeros((len(t),3,3))))
    ramp=T(fade(np.minimum(t-lo,hi-t)/.07))[:,None,None]
    opt=torch.optim.Adam([delta],lr=.009)
    witnesses={};indices=None
    anatomical=np.cross(np.array(m.ref.body.J[7]-m.ref.body.J[4]),-(m.ref.body.J[10]-m.ref.body.J[7]));anatomical/=np.linalg.norm(anatomical)
    rot_axis=T(anatomical);kernel=T([1,0,0])
    leftmat=T(np.broadcast_to(np.eye(3),(len(t),3,3)))
    for it in range(481):
        applied=delta*ramp
        # Keep the signed knee flexion and swing from the anatomical first
        # stage. Only flexion is needed to correct the route of the free leg.
        applied=torch.stack([applied[:,0],applied[:,1,:1]*kernel,applied[:,2]],1)
        rot=R0@matrix(qexp(applied))
        J,G,pts=S.geometry(rot)
        if it%40==0:
            current=S.J.detach().cpu().numpy().copy();current[:,[1,4,7,10]]=J.detach().cpu().numpy()
            added=S.contacts(pts.detach().cpu().numpy(),current,S.root.cpu().numpy(),t,on)
            witnesses.update({k:v for k,v in added.items() if k not in witnesses})
            if witnesses:
                keys=np.array(list(witnesses));ns=T(np.stack(list(witnesses.values())))
                indices=torch.as_tensor(keys,device='cuda')
            log('actual triangle solve',jump=name,iteration=it,intersecting_pairs=len(added),
                samples=len(set(k[0] for k in added)),constraints=len(witnesses))
        a=J[:,2];g=G[:,2];xyz=a[:,None]+rotate(g,shift)[:,None]+rotate((g@mount)[:,None],material)
        uv=pr.proj((xyz+S.P[:,None])/pr.ratio,slice(None))
        L=2.0*robust(uv-target_uv,6).mean()
        L+=1000*applied.square().mean()
        L+=3800*(applied[1:]-applied[:-1]).square().mean()+70000*(applied[2:]-2*applied[1:-1]+applied[:-2]).square().mean()
        L+=85000*(a[2:]-2*a[1:-1]+a[:-2]).square().mean()
        # Ankle twist may change, including dorsiflexion. The fit favours
        # the nearest natural orientation consistent with the source blade.
        L+=290*torch.relu(.83-rot[:,2].diagonal(dim1=-2,dim2=-1).sum(-1)).square().mean()
        bend=torch.atan2(rot[:,1,2,1],rot[:,1,2,2])
        weight=T(fade((t-on+.01)/.08)*fade((hi-t)/.14))
        L+=21000*(weight*torch.relu(.042-bend).square()).mean()
        L+=500*(weight*torch.relu(bend-.38).square()).mean()
        if indices is not None:
            tt=indices[:,:1]
            left=(pts[tt,indices[:,1:4]]*ns[:,None]).sum(-1).amin(1)
            right=(pts[tt,indices[:,4:7]]*ns[:,None]).sum(-1).amax(1)
            gap=torch.relu(.006-left+right)
            loss=torch.zeros(len(t),device='cuda').scatter_reduce(0,indices[:,0],gap,reduce='amax')
            L+=1500000*loss.square().mean()+35000*loss.amax().square()
        opt.zero_grad();L.backward();opt.step()
        if it in (279,379,439):
            for pg in opt.param_groups:pg['lr']*=.56
    q=continuous_quats(rot.detach().cpu().numpy());dq=[]
    for stamp,anchor in [(lo,q[0]),(hi,q[-1])]:
        h=2e-5;near=original(np.array([stamp-h,stamp+h]),surface=False)['body_local_rotation'][:,np.array(IDS)-1]
        qq=continuous_quats(near);qq*=np.where((qq*anchor).sum(-1)>=0,1.,-1.)[...,None];dq.append((qq[1]-qq[0])/(2*h))
    return t-m.start,q,dq


def run():
    OUT.mkdir(exist_ok=True);log('surface stage',device=torch.cuda.get_device_name(),previous=digest(FIRST/'candidate.npz'))
    m=ProgrammeMotion(FIRST);original=ProgrammeMotion(BASE)
    ts=[];qs=[];slopes=[];off=[0]
    for case in EXITS:
        t,q,d=fit(m,original,case);ts.extend(t);qs.extend(q);slopes.append(d);off.append(len(ts))
    note=read_json(FIRST/'fit_summary.json');note['jump_exit_refit'].update(surface_method=digest(Path(__file__)),surface_seed=digest(FIRST/'candidate.npz'))
    data=read_json(FIRST/'source.json');data['single_programme_joint_trajectory']=note
    write(OUT/'source.json',data);write(OUT/'fit_summary.json',note)
    for name in ['candidate','trajectory']:
        with np.load(FIRST/(name+'.npz')) as z:p=dict(z)
        p.update(csk_exit_seconds=ts,csk_exit_offsets=off,csk_exit_quat=qs,csk_exit_quat_d1=slopes)
        if name=='candidate':p['source_evidence_sha256']=digest(OUT/'source.json')
        else:p['candidate_sha256']=digest(OUT/'candidate.npz')
        tmp=OUT/(name+'.pending.npz');np.savez_compressed(tmp,**p);tmp.replace(OUT/(name+'.npz'))
    for name in ['modes.npz','visible_observations.npz','QUERY_POSE.cmd']:shutil.copyfile(BASE/name,OUT/name)
    log('surface saved',key=digest(OUT/'candidate.npz'))


if __name__=='__main__':run()
