"""Fit continuous full-body/boot poses to observed steel and persistent contact episodes."""
import json,sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from runner_image_review import ROOT, OLD, read_json
from joint_evidence import WORK, OBS, PROGRAM, digest, write
from joint_programme import T, array, mean_where, robust, mv
from joint_named_refit import NamedFit
from calibration.program_tracking.body_tracking.absolute_motion_state import curve_from_packet, evaluate_curve

def associate(segments, scores, reason, observed, cuts, blocked):
    """Choose among original line segments by independent source steel and adjacent image evidence."""
    n=len(reason);chosen=np.zeros((n,2),'i2');use=np.zeros((n,2),bool)
    for f in range(2):
        s=segments[:,f];valid=np.isfinite(s).all((2,3)) & (scores[:,f,:,3]>.5) & (scores[:,f,:,1]>=5)
        valid &= ~blocked[:,None]
        mid=np.nan_to_num(s.mean(2));v=np.nan_to_num(s[:,:,1]-s[:,:,0])
        size=np.maximum(1,np.linalg.norm(v,axis=2));u=v/size[...,None]
        direct=observed[:,f];ok=np.isfinite(direct).all(-1)
        offset=np.nan_to_num(direct[:,None])-mid[:,:,None]
        # Distance to the supporting line, with a relaxed end limit for partial ribbons.
        normal=np.abs(offset[...,0]*u[:,:,None,1]-offset[...,1]*u[:,:,None,0])
        axial=np.maximum(0,np.abs((offset*u[:,:,None]).sum(-1))-size[:,:,None]*.8)
        err=np.where(ok[:,None],normal+.3*axial,0).sum(2)/np.maximum(ok.sum(1,keepdims=True),1)
        rel=scores[:,f,:,0]/np.maximum(1,scores[:,f,:,:1].max(1))
        cost=-np.log(np.maximum(.01,rel))+.30*err
        good=(reason[:,f]!=3)&(reason[:,f]!=4)&(reason[:,f]!=5)
        valid &=good[:,None]
        cost=np.where(valid,cost,10000.)
        # Movement is evaluated relative to the foot cluster to allow for camera pan.
        denom=np.maximum(valid.sum(1,keepdims=True),1)
        center=(mid*valid[:,:,None]).sum(1)/denom
        loc=mid-center[:,None]
        active=valid.any(1)
        starts=np.where(active & (np.r_[True,~active[:-1]]|cuts))[0]
        ends=np.where(active & (np.r_[~active[1:],True]|np.r_[cuts[1:],True]))[0]
        for a,b in zip(starts,ends):
            path=np.zeros((b-a+1,3),'i2');acc=cost[a].copy()
            for i in range(a+1,b+1):
                delta=np.linalg.norm(loc[i-1,:,None]-loc[i,None],axis=-1)/np.maximum(8,(size[i-1,:,None]+size[i,None])*.5)
                angle=1-np.abs(u[i-1]@u[i].T)
                trans=acc[:,None]+np.minimum(3,delta)*1.2+angle*1.4
                path[i-a]=trans.argmin(0);acc=trans.min(0)+cost[i]
            state=int(acc.argmin())
            for i in range(b,a-1,-1):
                chosen[i,f]=state
                state=path[i-a,state]
        idx=np.arange(n);q=chosen[:,f]
        consistent=np.zeros(n,bool)
        dirs=u[idx,q];l=loc[idx,q];span=size[idx,q]
        pair=active[1:]&active[:-1]&~cuts[1:]&(np.abs((dirs[1:]*dirs[:-1]).sum(1))>.88)
        pair &= np.linalg.norm(l[1:]-l[:-1],axis=1)<np.maximum(5,(span[:-1]+span[1:])*.14)
        consistent[1:]|=pair;consistent[:-1]|=pair
        use[:,f]=active & ((ok.sum(1)>=2)&(err[idx,q]<5) | (consistent&(reason[:,f]==0)) | (consistent&(reason[:,f]==1)&(rel[idx,q]>.88)&(scores[idx,f,q,2]>=12)))
    return chosen,use

class RunnerFit(NamedFit):
    def __init__(self, mode):
        super().__init__(mode)
        self.mode='runner_'+mode+getattr(self,'audit_suffix','');self.out=WORK/self.mode;self.out.mkdir(exist_ok=True)
        parent=WORK/('named_'+mode)
        with np.load(parent/'candidate.npz') as z:start=curve_from_packet(z)
        d=np.concatenate([((start.position_controls-self.curve.position_controls)/.15)[:,None],Rotation.from_matrix(
            (self.curve.rotation_controls.transpose(0,1,3,2)@start.rotation_controls).reshape(-1,3,3)).as_rotvec().reshape(len(self.p),22,3)],1)
        with torch.no_grad():self.delta.copy_(T(d))
        with np.load(PROGRAM/'body_transfer_1119/review_arrays.npz') as z:
            kind=z['kind'];foot=z['foot'];anyice=z['anyice'];np.testing.assert_array_equal(z['pts'],self.pts)
        strong=np.isin(kind,['reviewed_stance','rotation_sequence','event_strip'])
        self.fixed=(strong[:,None] & (foot[:,None]==np.arange(2)) & self.train[:,None])
        self.fixed[kind=='opening_both']=self.train[kind=='opening_both',None]
        self.grounded=anyice & ~self.unsure & self.train & (self.flight==0)
        # The 3F preparation before the registered transition still has one skate on the ice.
        # A full source action list separates potential hops, flying entrances and jump boundaries.
        self.support=np.maximum(self.support,self.fixed.astype(float))
        self.positive=T(self.support);self.grip_ordinary=T(self.fixed)
        self.floor_fixed=T(self.fixed);self.floor_either=T(self.grounded)
        with np.load(ROOT/'raw_lines.npz') as z:
            np.testing.assert_array_equal(z['pts'],self.pts);segments=z['segments'];scores=z['scores'];reason=z['reason']
        withheld=np.zeros(self.n,bool)
        for a,b in read_json(ROOT/'image_method.json')['additional_test']:
            withheld|=(self.t>=a-.100001)&(self.t<=b+.100001)
        blocked=withheld|self.hidden
        obs=np.where(array(self.line_use)[...,None]>0,array(self.line),np.nan)
        cuts=np.r_[True,self.shots[1:]!=self.shots[:-1]]
        chosen,use=associate(segments,scores,reason,obs,cuts,blocked)
        samples=segments[np.arange(self.n)[:,None],np.arange(2)[None,:],chosen]
        self.band=T(np.nan_to_num(samples));self.band_use=T(use)
        np.savez_compressed(self.out/'material_choice.npz',pts=self.pts,chosen=chosen,used=use,withheld=blocked,
             source_seen=reason,fixed=self.fixed,either=self.grounded)
        self.obs_count.update(pixel_line_foot_exposures=int(use.sum()),fixed_stance_foot_exposures=int(self.fixed.sum()))
        self.doc['runner_contact_refit']=dict(parent=str(parent),source_sha256=digest(ROOT/'raw_lines.npz'),
            method_sha256=digest(__file__),pixel_split=read_json(ROOT/'image_method.json')['additional_test'],
            stance='Independently reviewed supporting foot remains grounded when a second foot is ambiguous. Unguarded ordinary skating uses a separate softer at-least-one-skate condition.')
        self.subrelative=[]
        for frac in (.25,.5,.75):
            t=(1-frac)*self.ref.times[:-1]+frac*self.ref.times[1:]
            self.subrelative.append(T(evaluate_curve(self.ref.relative_skate_curve,t)['rotations']))
        self.cache={}
    def phase_update(self):
        cp,identity=super().phase_update()
        bits=np.array([[0,0],[1,0],[0,1],[1,1]],bool)
        compatible=(~self.fixed[:,None]|bits[None]).all(2)
        cp=np.where(compatible,cp,0.);cp[self.grounded,0]*=.08
        cp/=cp.sum(1,keepdims=True).clip(1e-10)
        self.contact=T(cp)
        return cp,identity
    def state(self,sl):
        cache=getattr(self,'cache',None)
        if cache is not None and (sl.start,sl.stop) in cache:return cache[(sl.start,sl.stop)]
        return super().state(sl)
    def loss(self,a,b):
        sl=slice(a,b);state=super().state(sl);self.cache[(a,b)]=state
        terms=super().loss(a,b);self.cache.clear()
        line=state['shoe'][:,:,self.edge]
        def squared_to_strip(points):
            v=line[:,:,1:]-line[:,:,:-1]
            w=points[:,:,:,None]-line[:,:,None,:-1]
            u=((w*v[:,:,None]).sum(-1)/v.square().sum(-1)[:,:,None].clamp_min(.001)).clamp(0,1)
            return (w-u[...,None]*v[:,:,None]).square().sum(-1).min(-1).values
        pair=self.band[sl];sample=pair[:,:,:1]+(pair[:,:,1:]-pair[:,:,:1])*T(np.linspace(.08,.92,5))[None,None,:,None]
        new=squared_to_strip(sample)
        terms['new_source_material']=mean_where(18*(torch.sqrt(1+new/9)-1),self.band_use[sl,:,None])*1.4
        # Explicitly cover all directly read portions of the blade; missing extremities
        # of the observed segment cannot be hidden by a small median normal distance.
        ds=squared_to_strip(self.line[sl]);w=self.line_use[sl]
        terms['observed_runner_tail']=mean_where((torch.sqrt(ds+.01)-1.).clamp_min(0).square(),w)*1.4
        terms['original_named_material']*=1.5
        same=T(self.shots[a:b-1]==self.shots[a+1:b]);solid=self.floor_fixed[sl]
        ground=self.floor_either[sl]
        def closure(z,on,one):
            h=z*100
            bound=mean_where(h.square(),on)
            inferred=mean_where(robust(h.min(1).values,1.0),one)
            return bound+inferred*.20
        costs=[closure(state['low'],solid,ground)]
        ms=slice(a,b-1)
        bases=[self.subbasis[0],(self.mid_idx,self.mid_b,self.mid_beta),self.subbasis[1]]
        for (ix,bb,bt),relative in zip(bases,self.subrelative):
            jj,rot,_,_=self.pose(ix[ms],bb[ms],bt[ms])
            rr=rot[:,[7,8]]@self.bind_R@relative[ms]
            origin=jj[:,[7,8]]-mv(rr,self.ank)
            z=(origin[:,:,2]+(rr[:,:,2,:]@self.floor.T).amin(-1))*self.ratio
            costs.append(closure(z,solid[:-1]*solid[1:]*same[:,None],ground[:-1]*ground[1:]*same))
        terms['continuous_stance']=sum(costs)*5.
        return terms

if __name__=='__main__':
    name=sys.argv[1] if len(sys.argv)>1 else 'delivery'
    fit=RunnerFit(name);fit.run(int(sys.argv[2]) if len(sys.argv)>2 else 125)
