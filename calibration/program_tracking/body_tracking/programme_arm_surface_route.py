"""Choose a continuous arm route against the actual posed head or leg surface."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .body_prior import SMPLX_MODEL
from .programme_anatomy import skin_assignment
from .programme_held_pose import ease,unit
from .programme_world_motion import evaluate_fk


class ArmSurface:
    def __init__(self,packet):
        import torch
        self.T=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda')
        with np.load(SMPLX_MODEL) as z:
            self.shape=self.T(z['v_template']+z['shapedirs'][:,:,:10]@packet['betas'])
            self.weights=self.T(z['weights'])
            self.dirs=self.T(z['posedirs'].reshape(-1,486).T.copy())
            self.faces=z['f'];seg=skin_assignment(SimpleNamespace(weights=z['weights']))
        self.groups=np.array([0,1,2,0,1,2,0,3,4,0,3,4,0,0,0,5,6,7,6,7,8,9])[seg]
        self.parts=np.eye(10,dtype=int)[self.groups[self.faces]].sum(1).argmax(1)
        self.rest=self.T(packet['rest']);self.eye=torch.eye(3,device='cuda')
        self.p=packet

    def vertices(self,root,local,ids):
        import torch
        j,r,_,_=evaluate_fk(root,local,self.p,self.p['mount_local_m'])
        rot=self.T(r);loc=self.T(local[:,1:]);off=(loc-self.eye).flatten(1)
        at=(ids[:,None]*3+np.arange(3)).ravel()
        body=self.shape[ids]+(off@self.dirs[:,at]).reshape(len(root),len(ids),3)
        transform=torch.cat((rot,(self.T(j)-(rot@self.rest[:,:,None]).squeeze(-1))[:,:,:,None]),3)
        mat=(self.weights[ids]@transform.flatten(2)).reshape(len(root),len(ids),3,4)
        return ((mat[:,:,:,:3]@body[:,:,:,None]).squeeze(-1)+mat[:,:,:,3]).cpu().numpy()

    def route(self,root,local,times,indices,window,body_part,arm_part,camera,scale,baseline_options=(),*,swivel=False):
        rows=indices;clock=times[rows];a,b,pad=window
        alpha=ease((clock-a+pad)/pad)*ease((b+pad-clock)/pad)
        shoulder=16+arm_part%2;elbow=shoulder+2;wrist=shoulder+4
        source=local[rows].copy();qroot=root[rows];p=self.p
        j,r,_,_=evaluate_fk(qroot,source,p,p['mount_local_m'])
        # Body and hand are distant links: the opposed head or leg changes by
        # much less than a pixel under these upper-arm and elbow corrections.
        # Full closed-surface verification runs on the selected final pose.
        tri=self.faces[self.parts==body_part];vid,inv=np.unique(tri,return_inverse=True);tri=inv.reshape(-1,3)
        ref=self.vertices(qroot,source,vid);test=np.unique(self.faces[self.parts==arm_part])
        template=self.vertices(qroot,source,test)
        trees=[];centres=[];normals=[];bbox=[]
        for frame in ref:
            surface=frame[tri];centre=surface.mean(1)
            dirs=unit(np.cross(surface[:,1]-surface[:,0],surface[:,2]-surface[:,0]))
            trees.append(cKDTree(centre));centres.append(centre);normals.append(dirs)
            bbox.append((frame.min(0)-.018,frame.max(0)+.018))
        def signed(vertices):
            out=[]
            for n,points in enumerate(vertices):
                lo,hi=bbox[n];near=points[np.all((points>=lo)&(points<=hi),1)]
                if not len(near):out.append(0.);continue
                distance,ix=trees[n].query(near,k=4)
                sep=np.einsum('nki,nki->nk',near[:,None]-centres[n][ix],normals[n][ix])
                # Multiple nearby triangle normals avoid a single sliver at a seam.
                d=np.median(sep,axis=1);out.append(max(0.,-d.min()))
            return np.array(out)
        ray=unit(j[:,shoulder]-camera.camera_centres(rows)*scale)
        centre=ref.mean(1)
        away=unit(template.mean(1)-centre)
        start_uv=camera.project(j[:,[elbow,wrist]]/scale,rows)
        def assess(loc):
            xyz=self.vertices(qroot,loc,test);penetration=signed(xyz)
            pos=evaluate_fk(qroot,loc,p,p['mount_local_m'])[0]
            err=camera.project(pos[:,[elbow,wrist]]/scale,rows)-start_uv
            travel=np.linalg.norm(err,axis=2)
            return float(1950*(np.maximum(penetration-.012,0)/.023).max()**2+
                         280*np.mean((np.maximum(penetration-.008,0)/.013)**2)+
                         .16*(travel.max()/8)**2+np.mean((travel/8)**2)),float(penetration.max())
        choices=[(source,'current'),*baseline_options];best_score=np.inf;best_name=None
        def consider(loc,name):
            nonlocal best_score,best_name,best,best_gap
            score,gap=assess(loc)
            if score<best_score:best_score,best_name,best,best_gap=score,name,loc,gap
        best=source;best_gap=0
        for loc,name in choices:consider(loc,name)
        if swivel:
            # Swivelling about the shoulder-to-wrist line changes elbow depth
            # without changing wrist position or any finger material in the image.
            axis=unit(j[:,wrist]-j[:,shoulder])
            parent=p['parents'][shoulder]
            for angle in np.deg2rad(np.r_[np.arange(-165,0,10),np.arange(5,166,10)]):
                turn=Rotation.from_rotvec(axis*(alpha*angle)[:,None]).as_matrix()
                candidate=source.copy()
                candidate[:,shoulder]=r[:,parent].swapaxes(-1,-2)@turn@r[:,shoulder]
                candidate[:,wrist]=(turn@r[:,elbow]).swapaxes(-1,-2)@r[:,wrist]
                consider(candidate,f'fixed wrist, swivel {np.rad2deg(angle):.0f} degrees')
        for origin,label in [(source,'current'),(best.copy(),'prior')]:
            j,r,_,_=evaluate_fk(qroot,origin,p,p['mount_local_m'])
            for bone in (shoulder,elbow):
                if arm_part in (6,7) and bone==elbow:continue
                lever=(template.mean(1)-j[:,bone]);parent=p['parents'][bone]
                for direction in (ray,-ray,away,-away,unit(away+ray),unit(away-ray)):
                    axis=unit(np.cross(lever,direction))
                    for step in (.13,.25,.41,.60):
                        turn=Rotation.from_rotvec(axis*(alpha*step)[:,None]).as_matrix();candidate=origin.copy()
                        candidate[:,bone]=r[:,parent].swapaxes(-1,-2)@turn@r[:,bone]
                        consider(candidate,f'{label} bone {bone} {step}')
        local[rows]=best
        return dict(part=[body_part,arm_part],source_s=[a,b],route=best_name,estimated_depth_m=best_gap)

