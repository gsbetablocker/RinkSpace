"""Fit joint bend planes, limb clearance and the Lutz turn on the source clock."""
from pathlib import Path
import shutil
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.spatial.transform import Rotation
from whole_pose_audit import BASE,OUT,hinges,part_pairs,log
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK,OBS,read_json,write,digest
from joint_source_objective import tensor as T,matrix,qexp,LANDMARK
from visual_body_controls import Projection,rotate
from calibration.program_tracking.body_tracking.programme_anatomy import skin_assignment

CHAINS=np.array([[1,4,7],[2,5,8],[16,18,20],[17,19,21]])
CORE=[3,6,9,12,13,14,15]
E=lambda v:matrix(qexp(v))


def farthest(x,ids,n):
    selected=[np.argmin(np.linalg.norm(x[ids]-x[ids].mean(0),axis=1))]
    d=np.full(len(ids),np.inf)
    for _ in range(min(n,len(ids))-1):
        d=np.minimum(d,np.linalg.norm(x[ids]-x[ids[selected[-1]]],axis=1));selected.append(d.argmax())
    return ids[selected]


class Inputs:
    def __init__(self):
        self.m=m=ProgrammeMotion(BASE);self.t=m.pts/12800
        self.parent=m.ref.body.parents[:22]
        self.rest=m.ref.body.J*m.ref.body.scale*m.ref.binding.ratio
        self.bones=np.stack([np.stack([self.rest[b]-self.rest[a],self.rest[c]-self.rest[b],axis])
                             for (a,b,c),axis in zip(CHAINS,hinges(m))])
        with np.load(BASE/'result.npz') as z:
            self.j=z['native22_world_mid'];self.g=z['native_body_FK_world_R_mid']
            self.l=np.concatenate([self.g[:,:1],z['local_R_mid']],1)
            self.com=z['com_world_mid'];self.coco=z['COCO_world_mid'];self.uv=z['COCO_uv']
            self.edge=z['skate_edge_world_mid'].mean(axis=2);self.shot=z['source_shot_ids']
        with np.load(OUT/'baseline_scan.npz') as z:self.hit=z['counts'];self.hinge=z['hinges'];self.acc=z['angular_change']
        with np.load(WORK/'visible_programme/wholebody133.npz') as z:self.raw=z['raw'][:,:17]
        with np.load(OBS/'person_foreground.npz') as z:
            self.box=z['bounds'];self.dist=z['distance'].astype('f4');self.active=z['active']
        with np.load(BASE/'modes.npz') as z:self.support=z['conditional_foot'];self.jumps=z['jump_source_events']
        cache=Path(read_json(BASE/'player_mesh_check.json')['cache'])
        self.skin=np.load(cache/'vertices.npy',mmap_mode='r')
        surface=m.ref.binding.surface;lab=skin_assignment(surface)
        self.ids=np.concatenate([farthest(surface.shaped,np.flatnonzero(lab==j),16) for j in range(22) if np.any(lab==j)])
        self.attach=lab[self.ids];self.proj=Projection(m)
        groups=[[0,3,6,9,12],[1],[2],[4,7,10],[5,8,11],[16],[17],[18],[19],[20],[21],[15],[7],[8]]
        self.gids=groups
        # Cross sections come from this skater's actual shaped mesh. Torso
        # rings use smaller lateral spheres to represent their oblong shape.
        sphere=[];owner=[];gids=[];rad=[]
        rest=surface.shaped*m.ref.body.scale*m.ref.binding.ratio
        for g,(j,end) in enumerate([(0,12),(1,4),(2,5),(4,7),(5,8),(16,18),(17,19),(18,20),(19,21),(20,None),(21,None),(15,None)]):
            pts=rest[np.isin(lab,groups[g] if g not in (3,4) else [j])]-self.rest[j]
            if end is not None:
                v=self.rest[end]-self.rest[j];length=np.linalg.norm(v);axis=v/length
            elif g==11:axis=np.array([0.,1.,0.]);length=.14
            else:
                axis=pts.mean(0);axis/=np.linalg.norm(axis);length=np.quantile(pts@axis,.93)
            height=pts@axis
            for f in (.13,.37,.61,.84):
                ring=pts[np.abs(height-f*length)<max(.022,.18*length)]
                if len(ring)<5:continue
                center=ring.mean(0);center+=axis*(f*length-center@axis)
                dif=ring-center;dif-=np.outer(dif@axis,axis)
                radius=np.percentile(np.linalg.norm(dif,axis=1),66)
                spread=[0.] if g!=0 else [-.55,0.,.55]
                for shift in spread:
                    sphere.append(center+[shift*radius,0,0]);owner.append(j);gids.append(g)
                    rad.append(radius*(.66 if g==0 else .87))
        self.ball=np.array(sphere);self.owner=owner
        for g in (12,13):gids.extend([g]*6);rad.extend([.026,.033,.029,.022,.016,.015])
        self.rad=np.array(rad);self.ball_groups=np.array(gids)
        pairs=part_pairs()
        triplets=[(i,j,pairs.index((a,b))) for i,a in enumerate(gids) for j,b in enumerate(gids) if (a,b) in pairs]
        self.links=np.asarray(triplets).T
        self.ball_shoes=[]
        for side in (0,1):
            ankle=self.j[:,7+side];blade=self.edge[:,side]
            middle=blade[:,blade.shape[1]//2]
            front=blade[:,-1];rear=blade[:,0]
            self.ball_shoes.append(np.stack([ankle,.50*(ankle+middle),.55*front+.45*ankle,
                                             .65*rear+.35*ankle,front,rear],1))
        self.ball_shoes=np.concatenate(self.ball_shoes,1)
        # Only open translation of an observed skate at an actual gear/gear
        # crossing. The configured support foot retains its world pose.
        self.limb_gate=np.zeros((len(self.t),4,7))
        self.core_gate=np.zeros((len(self.t),len(CORE)))
        for k,(a,b,c) in enumerate(CHAINS):
            parts=([1,3,12],[2,4,13],[5,7,9],[6,8,10])[k]
            involved=np.array([any(g in parts for g in pair) for pair in pairs])
            h=self.hinge[:,k];bad=(h[:,0]<(-12 if k<2 else -22))|(h[:,1]>(40 if k<2 else 65))
            burst=np.pad(self.acc[:,[a-1,b-1,c-1]].max(1)>26,1)
            active=bad|burst|self.hit[:,involved].any(1)
            gain=gaussian_filter1d(maximum_filter1d(active.astype(float),13),2)
            self.limb_gate[:,k,:3]=gain[:,None]
            move=self.hit[:,involved].any(1)
            if k<2:
                move=self.hit[:,pairs.index((12,13))]>0
            g=gaussian_filter1d(maximum_filter1d(move.astype(float),9),2)
            if k<2:g*=~self.support[:,k]
            self.limb_gate[:,k,3:]=g[:,None]
        lz=(self.t>=116.78)&(self.t<=118.95)
        for k,j in enumerate(CORE):
            peak=np.pad(self.acc[:,j-1]>31,1)
            self.core_gate[:,k]=gaussian_filter1d(maximum_filter1d((lz|peak).astype(float),11),2)
        self.camera_centers=self.m.camera.midpoint['values'][:,13:16]*self.m.camera.scale*self.m.ref.binding.ratio


def fit_block(d,ii,iterations):
    n=len(ii);t=d.t[ii];l=T(d.l[ii]);J=T(d.j[ii]);G=T(d.g[ii]);rest=T(d.rest)
    B=T(d.bones);a,b,c=CHAINS.T
    h=l[:,a];oldk=l[:,b];g=h@oldk
    axis=F.normalize(rotate(h,B[:,0])+rotate(g,B[:,1]),dim=-1)
    ga=T(d.limb_gate[ii]);gc=T(d.core_gate[ii]);scale=T([1.,1.,1.,.43,.43,.43,.8])
    x=torch.nn.Parameter(T(np.zeros((n,4,7))));y=torch.nn.Parameter(T(np.zeros((n,7,3))))
    obs=T(np.nan_to_num(d.raw[ii,:,:2]));conf=T(np.nan_to_num(np.clip((d.raw[ii,:,2]-.9)/2.5,0,1)))
    target=T(d.uv[ii]);baseuv=T(d.coco[ii]);camera=T(d.camera_centers[ii]);pr=d.proj
    def project(x):return pr.proj(x/pr.ratio,ii)
    bias=target-project(baseuv)
    cok=G[:,LANDMARK].transpose(-1,-2)@(baseuv-J[:,LANDMARK])[...,None]
    ids=d.ids;owner=d.attach
    src=T(np.array(d.skin[ii][:,ids]));srel=rotate(G[:,owner].transpose(-1,-2),src-J[:,owner])
    box=T(d.box[ii]);sdf=T(d.dist[ii])[:,None];active=T(d.active[ii])
    def maskcost(v):
        uv=project(v);grid=(2*(uv-box[:,None,:2])/(box[:,None,2:]-box[:,None,:2]).clamp_min(1)-1)[:,:,None]
        return F.grid_sample(sdf,grid,mode='bilinear',padding_mode='border',align_corners=False)[:,0,:,0]
    srcdist=maskcost(src).detach()
    ball=T(d.ball);owner_b=d.owner;links=d.links;li,ri,pi=links
    radii=T(d.rad[li]+d.rad[ri]);pairweight=T(np.clip(d.hit[ii][:,pi],0,1))
    foot=T(d.ball_shoes[ii]);footowner=[7]*6+[8]*6
    foot_local=rotate(G[:,footowner].transpose(-1,-2),foot-J[:,footowner])
    raw_foot=project(foot)
    # Geometric hinge angle supplies magnitude without copying the sign of
    # a backwards knee. It remains well defined near a straight leg.
    ang=(F.normalize(B[:,0],dim=-1)*F.normalize(rotate(oldk,B[:,1]),dim=-1)).sum(-1).clamp(-1,1).acos()
    neutral=(F.normalize(B[:,0],dim=-1)*F.normalize(B[:,1],dim=-1)).sum(-1).clamp(-1,1).acos()
    desired=E(B[:,2]*(ang-neutral).clamp(.015,2.65)[...,None])
    signs=T(d.hinge[ii,:,0]);off=T(d.hinge[ii,:,1])
    hinge_weight=(.1+torch.clamp((-signs-5)/22,0,1)+.7*torch.clamp((off-36)/42,0,1))
    lz=T(((t>=116.74)&(t<=118.98)).astype(float))
    right=np.array(d.support[ii]);both=T(right)
    parent=d.parent
    opt=torch.optim.Adam([x,y],lr=.018)
    for step in range(iterations):
        u=x*ga*scale;v=y*gc[...,None]
        swing=E(u[:,:,:1]*axis+u[:,:,3:6])
        thigh=swing@h@E(u[:,:,1:2]*F.normalize(B[:,0],dim=-1))
        shin=swing@g@E(u[:,:,6:7]*B[:,2])@E(u[:,:,2:3]*F.normalize(B[:,1],dim=-1))
        joint=thigh.transpose(-1,-2)@shin
        end=shin.transpose(-1,-2)@g@l[:,c]
        r=l.clone();r[:,a]=thigh;r[:,b]=joint;r[:,c]=end;r[:,CORE]=l[:,CORE]@E(v)
        P=[J[:,0]];Q=[r[:,0]]
        for k in range(1,22):
            p=parent[k];P.append(P[p]+rotate(Q[p],rest[k]-rest[p]));Q.append(Q[p]@r[:,k])
        pos=torch.stack(P,1);rot=torch.stack(Q,1)
        vertex=pos[:,owner]+rotate(rot[:,owner],srel)
        shoe=pos[:,footowner]+rotate(rot[:,footowner],foot_local)
        balls=torch.cat([pos[:,owner_b]+rotate(rot[:,owner_b],ball),shoe],1)
        dif=balls[:,li]-balls[:,ri];sep=dif.norm(dim=-1)
        overlap=torch.relu(radii+.006-sep)
        # A silhouette observation constrains movement normal to the camera
        # ray. Use the source mask as well as joints, including bent limbs.
        uv=project(pos[:,LANDMARK]+(rot[:,LANDMARK]@cok)[...,0])+bias
        pix=(uv-target).norm(dim=-1)
        err=(uv-obs).norm(dim=-1);before=(target-obs).norm(dim=-1)
        Fmask=maskcost(vertex)
        L=.15*torch.sqrt(1+pix.square()).mean()+.95*(torch.relu(err-before)*conf).mean()
        L+=.38*(torch.minimum(err,80+torch.zeros_like(err))*conf).mean()
        L+=.7*(torch.relu(Fmask-srcdist)*active[:,None]).mean()+.32*(Fmask*active[:,None]).mean()
        shoe_uv=(project(shoe)-raw_foot).norm(dim=-1)
        L+=3*shoe_uv.mean()+torch.relu(shoe_uv-1.2).square().mean()*2
        L+=105*(hinge_weight*(joint-desired).square().mean((-1,-2))).mean()
        L+=22000*(overlap.square()*(.07+pairweight)).amax(1).mean()
        L+=14000*(overlap.square()*pairweight).sum(1).mean()/60
        D=r[1:].transpose(-1,-2)@r[:-1];acc=(D[1:]-D[:-1]).square().mean((-1,-2))
        L+=((90+1200*lz[1:-1,None])*acc).mean()+45*(acc.amax(1)).mean()
        # Relative and world curvature discriminate an articulated jerk
        # from the skater's actual rapid rotation into the landing.
        rel=rotate(rot[:,0,None].transpose(-1,-2),pos-pos[:,:1])
        L+=3000*(pos.diff(n=2,dim=0).square()+rel.diff(n=2,dim=0).square()).mean()
        L+=14*x.square().mean()+155*x.diff(dim=0).square().mean()+240*x.diff(n=2,dim=0).square().mean()
        L+=70*y.square().mean()+35*y.diff(dim=0).square().mean()
        L+=850*(pos[:,[7,8]]-J[:,[7,8]]).square().mean()
        opt.zero_grad();L.backward();opt.step()
        if step in (iterations//2,iterations*4//5):opt.param_groups[0]['lr']*=.45
    if not torch.isfinite(L):raise ValueError('Non-finite source or anatomy objective')
    return torch.cat([u.flatten(1),v.flatten(1)],1).detach().cpu().numpy(),float(L.detach())


def save(controls,bones,out,pelvis=None):
    out.mkdir(exist_ok=True)
    info=read_json(BASE/'fit_summary.json');info['whole_anatomy_refit']=dict(parent=digest(BASE/'candidate.npz'),
        method=digest(Path(__file__)),range_seconds=[22.12,188.68],components=['left leg','right leg','left arm','right arm','trunk and neck'])
    if pelvis:
        info['whole_anatomy_refit']['pelvis_window_source_seconds']=(np.asarray(pelvis['pelvis_seconds'])[[0,-1]]+22.12).tolist()
    doc=read_json(BASE/'source.json');doc['single_programme_joint_trajectory']=info
    write(out/'fit_summary.json',info);write(out/'source.json',doc)
    for name in ('candidate','trajectory'):
        with np.load(BASE/(name+'.npz')) as z:packet=dict(z)
        packet.update(csk_anatomy_controls=controls,csk_anatomy_bones=bones)
        if pelvis:packet.update({'csk_'+k:v for k,v in pelvis.items()})
        packet['source_evidence_sha256' if name=='candidate' else 'candidate_sha256']=digest(out/('source.json' if name=='candidate' else 'candidate.npz'))
        tmp=out/(name+'.pending.npz');np.savez_compressed(tmp,**packet);tmp.replace(out/(name+'.npz'))
    for name in ('modes.npz','visible_observations.npz','QUERY_POSE.cmd'):shutil.copyfile(BASE/name,out/name)


def fit():
    d=Inputs();n=len(d.t);sum_u=np.zeros((n,49));weight=np.zeros(n);chunk=480;pad=24
    for a in range(0,n,chunk):
        lo=max(0,a-pad);hi=min(n,a+chunk+pad);file=OUT/f'control_{a:05d}.npz'
        if file.exists():
            with np.load(file) as z:u=z['u'];cost=float(z['cost'])
        else:
            u,cost=fit_block(d,np.arange(lo,hi),145)
            np.savez_compressed(file,u=u,cost=cost)
        w=np.ones(hi-lo)
        if lo>0:w[:2*pad]=np.linspace(0,1,2*pad)
        if hi<n:w[-2*pad:]=np.linspace(1,0,2*pad)
        sum_u[lo:hi]+=u*w[:,None];weight[lo:hi]+=w
        log('source and anatomy fit',frames=[lo,hi],loss=cost)
    controls=sum_u/weight[:,None];np.savez_compressed(OUT/'proposal.npz',controls=controls,bones=d.bones)
    save(controls,d.bones,OUT/'fitted')


if __name__=='__main__':fit()
