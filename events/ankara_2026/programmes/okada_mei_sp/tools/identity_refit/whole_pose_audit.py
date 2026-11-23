"""Count noncoplanar triangle crossings on the complete source-clock replay."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from calibration.program_tracking.body_tracking.programme_anatomy import skin_assignment, hinge_angles
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK, digest, read_json, write

BASE=WORK/'jump_opening_motion'
OUT=WORK/'whole_anatomy_1122'
NAMES=['trunk','L thigh','R thigh','L lower leg','R lower leg','L upper arm','R upper arm',
       'L forearm','R forearm','L hand','R hand','head','L skate','R skate']


def log(stage,**data):
    record=json.dumps(dict(stage=stage,**data),ensure_ascii=False)
    with (OUT/'run.jsonl').open('a',encoding='utf8') as f:f.write(record+'\n')
    print(record,flush=True)


def hinges(model):
    r=model.ref.body.J
    axes=[np.cross(r[a]-r[k],-(r[b]-r[a])) for k,a,b in ((4,7,10),(5,8,11))]
    axes += [np.cross(r[k+2]-r[k],[0.,0.,1.]) for k in (18,19)]
    axes=np.array(axes)
    return axes/np.linalg.norm(axes,axis=1,keepdims=True)


def part_pairs():
    adjacent={(0,i) for i in (1,2,5,6,11)}
    adjacent.update([(1,3),(2,4),(3,12),(4,13),(5,7),(6,8),(7,9),(8,10)])
    return [(a,b) for a in range(len(NAMES)) for b in range(a+1,len(NAMES)) if (a,b) not in adjacent]


def batch_faces(centres,ids,width):
    if len(ids)<=width:
        return [np.pad(ids,(0,width-len(ids)),constant_values=-1)]
    axis=np.ptp(centres[ids],axis=0).argmax()
    seq=ids[centres[ids,axis].argsort()]
    cut=len(seq)//2
    return batch_faces(centres,seq[:cut],width)+batch_faces(centres,seq[cut:],width)


def crosses(a,b,tri):
    ray=b-a;e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0]
    h=torch.cross(ray,e2,dim=1);den=(e1*h).sum(1)
    good=den.abs()>1e-13;inv=torch.where(good,1/den,0.)
    s=a-tri[:,0];u=(s*h).sum(1)*inv
    q=torch.cross(s,e1,dim=1);v=(ray*q).sum(1)*inv;t=(e2*q).sum(1)*inv
    return good&(u>=0)&(v>=0)&(u+v<=1)&(t>1e-8)&(t<1-1e-8)


class SurfaceAudit:
    def __init__(self,m,topology):
        surf=m.ref.binding.surface
        tags=np.array([0,1,2,0,3,4,0,3,4,0,3,4,0,0,0,11,5,6,7,8,9,10])
        lab=tags[skin_assignment(surf)][surf.faces]
        # Use all faces; assignment at a seam uses the majority skin region.
        face_part=np.where(lab[:,1]==lab[:,2],lab[:,1],lab[:,0])
        k=len(surf.shaped);sf=topology['skate_lower_faces'];uf=topology['skate_upper_faces']
        n=int(sf.max())+1;u=int(uf.max())+1
        self.faces=np.concatenate([surf.faces,k+sf,k+n+uf,k+n+u+sf,k+2*n+u+uf])
        face_part=np.r_[face_part,np.full(len(sf)+len(uf),12),np.full(len(sf)+len(uf),13)]
        rest=np.concatenate([surf.shaped,topology['skate_lower'][0,0],topology['skate_upper'][0,0],
                             topology['skate_lower'][0,1],topology['skate_upper'][0,1]])
        assert len(rest)==self.faces.max()+1
        centers=rest[self.faces].mean(1);groups=[];owner=[]
        for i in range(len(NAMES)):
            rows=batch_faces(centers,np.flatnonzero(face_part==i),24)
            groups.extend(rows);owner.extend([i]*len(rows))
        self.pairs=part_pairs()
        groups=np.stack(groups);self.groups=torch.as_tensor(groups,device='cuda')
        self.face_tensor=torch.as_tensor(self.faces.astype('i8'),device='cuda')
        owner=np.asarray(owner);self.group_pairs=[]
        for a,b in self.pairs:
            x,y=np.meshgrid(np.flatnonzero(owner==a),np.flatnonzero(owner==b),indexing='ij')
            self.group_pairs.extend(np.stack([x.ravel(),y.ravel()],1))
        block=np.asarray(self.group_pairs);self.group_pairs=torch.as_tensor(block,device='cuda')
        pair_id={p:i for i,p in enumerate(self.pairs)}
        self.which=torch.as_tensor([pair_id[owner[a],owner[b]] for a,b in block],device='cuda')

    def scan(self,vertices):
        v=torch.as_tensor(vertices,dtype=torch.float32,device='cuda')
        tri=v[:,self.face_tensor];lo=tri.amin(2);hi=tri.amax(2)
        ids=self.groups.clamp_min(0);valid=self.groups>=0
        gl=lo[:,ids].masked_fill(~valid[None,:,:,None],float('inf')).amin(2)
        gh=hi[:,ids].masked_fill(~valid[None,:,:,None],-float('inf')).amax(2)
        out=np.zeros((len(v),len(self.pairs)),np.int32)
        examples=np.full((len(v),len(self.pairs),2),-1,np.int32)
        for base in range(0,len(self.group_pairs),40000):
            a,b=self.group_pairs[base:base+40000].T
            t,g=torch.where(((gl[:,a]<=gh[:,b])&(gl[:,b]<=gh[:,a])).all(-1))
            for start in range(0,len(g),2048):
                i=t[start:start+2048];j=g[start:start+2048]
                l=self.groups[a[j]];r=self.groups[b[j]]
                ll=lo[i[:,None],l];lh=hi[i[:,None],l];rl=lo[i[:,None],r];rh=hi[i[:,None],r]
                ok=((ll[:,:,None]<=rh[:,None])&(rl[:,None]<=lh[:,:,None])).all(-1)
                ii,x,y=torch.where(ok&(l>=0)[:,:,None]&(r>=0)[:,None])
                if not len(ii):continue
                f=l[ii,x];h=r[ii,y];tt=i[ii];pair=self.which[base+j[ii]]
                # Adjacent triangles share material by construction.
                near=(self.face_tensor[f,:,None]==self.face_tensor[h,None,:]).flatten(1).any(1)
                f,h,tt,pair=[s[~near] for s in (f,h,tt,pair)]
                A=tri[tt,f].double();B=tri[tt,h].double()
                hit=torch.zeros(len(A),dtype=torch.bool,device='cuda')
                for k in range(3):
                    hit|=crosses(A[:,k],A[:,(k+1)%3],B)|crosses(B[:,k],B[:,(k+1)%3],A)
                t0,p0,f0,h0=[s[hit].cpu().numpy() for s in (tt,pair,f,h)]
                np.add.at(out,(t0,p0),1)
                examples[t0,p0,0]=f0;examples[t0,p0,1]=h0
        return out,examples


def run(folder,output,between=False):
    m=ProgrammeMotion(folder)
    proof=folder/'player_mesh_check.json'
    cached=proof.exists() and read_json(proof).get('model')==digest(folder/'candidate.npz')
    cache=Path(read_json((folder if cached else BASE)/'player_mesh_check.json')['cache'])
    skin=np.load(cache/'vertices.npy',mmap_mode='r')
    with np.load(cache/'state.npz') as z:
        np.testing.assert_array_equal(z['pts'],m.pts)
        low=z['skate_lower'];up=z['skate_upper']
        audit=SurfaceAudit(m,dict(skate_lower_faces=z['skate_lower_faces'],skate_upper_faces=z['skate_upper_faces'],
                                 skate_lower=low[:1],skate_upper=up[:1]))
    pts=(m.pts[1:]+m.pts[:-1])//2 if between else m.pts
    counts=[];witness=[]
    for a in range(0,len(pts),16):
        s=slice(a,a+16)
        if cached and not between:
            v=np.concatenate([skin[s],low[s,0],up[s,0],low[s,1],up[s,1]],axis=1)
        else:
            live=m(pts[s]/12800,surface=True)
            v=np.concatenate([live['body_vertices_m'],live['shoe_lower_m'][:,0],live['shoe_upper_m'][:,0],
                              live['shoe_lower_m'][:,1],live['shoe_upper_m'][:,1]],axis=1)
        c,w=audit.scan(v);counts.extend(c);witness.extend(w)
        if a%1600==0:log('mesh scan',model=folder.name,between=between,frames=a+len(v),total=len(pts))
    counts=np.asarray(counts);witness=np.asarray(witness)
    if between or not (folder/'result.npz').exists():
        np.savez_compressed(output,model=digest(folder/'candidate.npz'),pts=pts,pairs=audit.pairs,names=NAMES,
                            counts=counts,witness=witness,faces=audit.faces)
        log('candidate mesh complete',model=folder.name,crossed_frames=int((counts.sum(1)>0).sum()))
        return
    with np.load(folder/'result.npz') as z:
        r=z['local_R_mid'];j=z['native22_world_mid'];com=z['com_world_mid']
        h=np.stack([np.rad2deg(hinge_angles(r[:,joint-1],axis)).T for joint,axis in zip([4,5,18,19],hinges(m))],axis=1)
        inc=Rotation.from_matrix((r[:-1].swapaxes(-1,-2)@r[1:]).reshape(-1,3,3)).as_rotvec().reshape(len(r)-1,21,3)
        acc=np.rad2deg(np.linalg.norm(np.diff(inc,axis=0),axis=-1))
        root=z['Q_world_mid'];rel=(root[:,None].swapaxes(-1,-2)@(j-j[:,:1])[...,None])[...,0]
        disp=np.linalg.norm(np.diff(rel,n=2,axis=0),axis=-1)
    np.savez_compressed(output,model=digest(folder/'candidate.npz'),pts=m.pts,pairs=audit.pairs,names=NAMES,
                        counts=counts,witness=witness,faces=audit.faces,hinges=h,angular_change=acc,
                        joint_second_difference=disp,com_accel=np.diff(com,n=2,axis=0)/.02**2)
    log('mesh complete',model=folder.name,frames=len(counts),crossed_frames=int((counts.sum(1)>0).sum()),
        counts_by_pair={NAMES[a]+'/'+NAMES[b]:int((counts[:,i]>0).sum()) for i,(a,b) in enumerate(audit.pairs) if counts[:,i].any()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--between',action='store_true')
    a=p.parse_args();run(a.model,a.output,a.between)
