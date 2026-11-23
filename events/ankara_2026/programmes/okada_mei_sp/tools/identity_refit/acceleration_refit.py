"""Refit peak intervals on the saved articulated spline with fixed skate material, anatomy and source clock."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy import sparse as sp

from acceleration_review import coherent
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve, RotationChartDomainError, _exp, _log
from calibration.program_tracking.body_tracking.absolute_motion_state import evaluate_curve,curve_from_packet,inverse_right_jacobian
from calibration.program_tracking.body_tracking.body_gpu_linear import CuDSS
from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry
from calibration.program_tracking.body_tracking.skate_physics import fk_state,batch_features
from compare import bind
from joint_source_objective import LANDMARK,material_points
from opening_support import samples
from source_joint_refit import POLICY,log,save
from source_review import digest,whole_skate_observations
from world_motion_refit import WorldMotion,block_matrix,differences,project


def local_curve(full,ix):
    a,b=ix[0],ix[-1]+1
    k=full.knots[a:b+4].copy()
    k[:4]=k[3];k[-4:]=k[-4]
    return AbsoluteMotionCurve(k,full.position_controls[a:b],full.rotation_controls[a:b],
                               full.edge_reference_quaternion[a:b-1])


class Programme:
    jac=WorldMotion.jac
    def __init__(self,a):
        self.ref,self.cam,_,_,self.packet=bind(a.prepared,a.parent/'source.json',a.parent/'candidate.npz')
        self.full=self.ref.absolute_curve;self.ratio=self.ref.binding.ratio;self.mass=ContinuousMassGeometry(self.ref)
        self.follow=bool(a.follow)
        self.impulses=a.impulses
        self.coupled=a.coupled
        self.hz=getattr(a,'physics_hz',400 if self.follow else 200)
        self.stride=self.hz//50
        self.pts=self.ref.p['pts'];self.seconds=self.pts/12800
        self.clock=self.pts[0]+np.arange((len(self.pts)-1)*self.stride+1)*(12800//self.hz)
        self.mat=material_points(self.ref.binding)[[3,4,0,6]]
        self.mat_labels=[7]*4+[8]*4
        self.parents=self.ref.body.parents[:22];self.ancestor=np.zeros((22,22),bool)
        for i in range(22):
            j=i
            while j>=0:
                self.ancestor[i,j]=True
                if not j:break
                j=int(self.parents[j])
        with np.load((a.follow.parent if self.follow else a.parent)/'joint_source_measurements.npz') as z:
            assert str(z['candidate'])==digest(a.follow if self.follow else a.parent/'candidate.npz')
            self.body_uv=z['uv'];self.shoe_uv=z['shoe'][:,:,[3,4,0,6]]
        with np.load(a.parent/'result.npz') as z:
            r=z['native_body_FK_world_R_mid'][:,LANDMARK];diff=z['COCO_world_mid']-z['native22_world_mid'][:,LANDMARK]
            self.attach=np.einsum('ntji,ntj->nti',r,diff)
        self.ledger=np.load(a.parent/'body_observations.npz')
        self.fixed_path=a.work/'fixed_200.npz'
        self.support=np.zeros((len(self.clock),2),bool)
        for e in self.ref.source_document['source_episode_review']['episodes']:
            if e['kind']=='support_candidate' and e.get('foot') in (0,1):
                self.support[(self.clock>=e['start_pts'])&(self.clock<=e['end_pts_inclusive']),e['foot']]=True
        protected=list(samples(self.ref,POLICY))
        if a.impulses:
            intervals=[(29.04,29.26),(76.78,76.82),(159.06,159.10),(175.70,175.74),(177.52,177.56)]
            for lo,hi in intervals:
                protected.extend(np.arange(lo-.012,hi+.0145,.0025)-self.seconds[0])
        for sec in (() if self.follow else (159.08,175.72,177.54)):
            i=np.searchsorted(self.pts,round(sec*12800))
            protected.extend(self.ref.times[i]+self.cam.readout_times(np.array([i]))[0]*np.linspace(-.5,.5,9))
        self.locked=np.unique(self.full.basis_sparse(protected).indices)
        review_path=getattr(a,'review_path',a.programme/'fit_v11/acceleration_pixels_1119.json')
        self.rows=json.loads(review_path.read_text('utf8'))['rows']
        self.boot_check=a.boot_check
        if a.boot_check:
            self.rows+=json.loads((a.programme/'fit_v11/turn_boot_1119.json').read_text('utf8'))['rows']
        self.identity=digest(a.parent/'candidate.npz')
        if self.follow:
            origin=a.observations
            self.dirs=np.stack([np.cos(np.arange(12)*np.pi/6),np.sin(np.arange(12)*np.pi/6)],1)
            with np.load(origin/'input/shoe_occlusion_source.npz') as obs:
                self.valid_outline=(obs['role']==1)&obs['visible']&~obs['partial_boundary']&(obs['source_pair_overlap']<.12)[:,None]
                self.extent=(np.nan_to_num(obs['region'])@self.dirs.T).max(-2)
            for x in json.loads(whole_skate_observations(a.programme).read_text('utf8')).get('source_outline_review_exclusions',[]):
                if 'foot' in x and 'pts' in x:self.valid_outline[self.pts==x['pts'],x['foot']]=False
            with np.load(a.shared/'parent_material_uv.npz') as z:self.surface=z['material'][7:]*self.ratio
            with np.load(a.follow.parent/'joint_source_measurements.npz') as z:self.surface_uv=z['shoe'][:,:,7:]
            with np.load(a.parent/'joint_source_measurements.npz') as z:
                self.previous_extent=(z['shoe'][:,:,7:]@self.dirs.T).max(-2)


class Window:
    def __init__(self,p,section):
        self.p=p
        margin=.075 if p.impulses else .14
        lo,hi=section['first']/12800-margin,section['last']/12800+margin
        g=p.full.knots
        centre=(g[1:-3]+g[2:-2]+g[3:-1])/3+p.seconds[0]
        active=np.flatnonzero((centre>=lo)&(centre<=hi)&~np.isin(np.arange(len(centre)),p.locked))
        a=max(0,active[0]-8);b=min(len(centre),active[-1]+9);self.ix=np.arange(a,b)
        self.curve=local_curve(p.full,self.ix);self.active=active-a
        start=p.seconds[0]+g[active[0]]-.075;end=p.seconds[0]+g[active[-1]+4]+.075
        self.ids=np.flatnonzero((p.clock>=round(start*12800))&(p.clock<=round(end*12800))&
            (p.clock>=round((p.seconds[0]+self.curve.knots[0])*12800))&(p.clock<=round((p.seconds[0]+self.curve.knots[-1])*12800)))
        self.t=(p.clock[self.ids]-p.pts[0])/12800.;self.time=p.clock[self.ids]/12800
        self.base=p.ref.at(self.t);self.shot=p.cam.shot_ids[self.ids//p.stride]
        self.native=np.flatnonzero(self.ids%p.stride==0);self.frames=self.ids[self.native]//p.stride
        self.cam=p.cam.midpoint['values'][self.frames]
        self.focus=lo<=29.16<=hi
        joints=set()
        for j in section['joints']:
            joints.update(np.where(p.ancestor[j])[0])
        # Joint centres depend on their ancestors. Rotating a terminal end alone has no positional effect.
        for f in section['feet']:joints.update((1+f,4+f,7+f))
        if p.follow:
            for f in np.where(p.support[self.ids].any(0))[0]:joints.update((1+f,4+f,7+f))
        both=len(section['feet'])==2 or section['com'] or 0 in section['joints']
        if both:joints.update((0,1,2,4,5,7,8))
        if p.coupled:joints.update(range(22))
        if self.focus:joints.update((1,4,7))
        joints.difference_update([10,11,15,20,21])
        self.group=([-1] if (both or 0 in joints) and not self.focus else [])+sorted(map(int,joints))
        if not self.group:self.group=[0]
        self.n=len(self.t);self.nd=3*len(self.group)
        self.support=p.support[self.ids]
        self.d2=differences(self.n,2,1/p.hz)
        self.d3=differences(self.n,3,1/p.hz)
        self.column_ids=(self.active[:,None]*self.nd+np.arange(self.nd)).ravel()
        self.size=len(self.column_ids)
        self.labels=list(range(22))+p.mat_labels
        self.scale=p.cam.scale*p.ratio
        self.uv_previous=np.concatenate([p.body_uv[self.frames],p.shoe_uv[self.frames].reshape(len(self.frames),8,2)],1)
        self.target_row=[];self.target_feature=[];self.bounds=[];self.box_w=[]
        for row in p.rows:
            if row['role']!='fit' or row['pts'] not in p.pts[self.frames]:continue
            self.target_row.append(int(np.searchsorted(p.pts[self.frames],row['pts'])))
            self.target_feature.append(17+4*row.get('foot',0)+{3:0,4:1,6:3}[row['feature']]);self.bounds.append(row['box_px'])
            self.box_w.append(4.2 if row['feature']==6 else 2.2)
        self.target_row=np.array(self.target_row,int);self.target_feature=np.array(self.target_feature,int)
        self.bounds=np.array(self.bounds);self.box_w=np.array(self.box_w)
        self.turn_polish=False
        self.obs_index=np.argsort(p.ledger['model_joint_ids'][self.frames],axis=1)
        self.kp=np.take_along_axis(p.ledger['uv'][self.frames],self.obs_index[:,:,None],axis=1)
        self.kp_use=np.take_along_axis(p.ledger['use'][self.frames],self.obs_index,axis=1)
        # Use original controls even on truncated ends. Only interior controls can change.
        self.original,self.photo0,self.h0,_,_,_,_,_=self.geometry(self.curve,False)
        self.outlines=[]
        if p.follow:
            _,_,_,_,_,R,O,_=self.geometry(self.curve,False)
            for f in (0,1):
                mask=np.flatnonzero(p.valid_outline[self.frames,f])
                if not len(mask):continue
                ri=self.native[mask];ii=self.frames[mask];su=p.surface_uv[ii,f]
                worst=(su@p.dirs.T).argmax(1)
                loc=p.surface[worst];xyz=O[ri,f,None]+np.einsum('nij,nkj->nki',R[ri,f],loc)
                offset=su[np.arange(len(ri))[:,None],worst]-project(self.cam[mask],xyz,self.scale)
                self.outlines.append((f,mask,ri,ii,loc,offset))
        original= self.original
        self.proj_offset=self.uv_previous-project(self.cam,self.photo0,self.scale)
        self.target=original.copy()
        width=2*round((.0325 if p.impulses else .08)*p.hz)+1
        self.acc_target=coherent(self.d2@original.reshape(self.n,-1),self.shot[1:-1],width)
        self.jerk_target=coherent(self.d3@original.reshape(self.n,-1),self.shot[2:-1],width)
        self.anchors=np.flatnonzero(np.isin(p.clock[self.ids],[round(v*12800) for v in (159.08,175.72,177.54)])) if p.follow else np.array([],int)
        self.anchor_target=evaluate_curve(self.curve,self.t[self.anchors]) if len(self.anchors) else None
        if self.focus:
            with np.load(p.fixed_path) as fixed_state:
                fixed=fixed_state['steel'][:,0]
            if p.hz==200:fixed=fixed[self.ids]
            else:
                from scipy.interpolate import CubicSpline
                fixed=CubicSpline(p.fixed['pts'],fixed,axis=0)(p.clock[self.ids])
            y=original[:,22:24];edge=5
            f=np.clip((self.time-(29.16-.23))/.46,0,1)
            offs=(1-f[:,None,None])*np.median(y[:edge]-fixed[:edge],axis=0)+f[:,None,None]*np.median(y[-edge:]-fixed[-edge:],axis=0)
            fixed=fixed+offs
            use=np.clip((.24-abs(self.time-29.16))/.09,0,1)
            self.target[:,22:24]=(1-use[:,None,None])*y+use[:,None,None]*fixed
            for arr,op,u in [(self.acc_target,self.d2,use[1:-1]),(self.jerk_target,self.d3,use[2:-1])]:
                slots=arr.reshape(len(arr),-1,3)
                for j in (0,1):
                    slots[:,22+j]=(1-u[:,None])*slots[:,22+j]+u[:,None]*(op@fixed[:,j])
        self.weights_pos=np.r_[np.full(22,140.),np.full(8,140.),500.]
        self.weights_acc=np.r_[np.full(22,.65),np.full(8,.9),2.]
        self.weights_jerk=np.r_[np.full(22,.0025),np.full(8,.004),.008]
        self.weights_pos[22:24]=250. if self.focus else 140.
        self.weights_acc[22:24]=2. if self.focus else .9
        if p.impulses:
            self.weights_pos*=16.
        if p.coupled:
            self.weights_acc[section['joints']]*=3.
            for foot in section['feet']:self.weights_acc[22+4*foot:24+4*foot]*=3.

    def geometry(self,c,linear):
        p=self.p;ev=evaluate_curve(c,self.t,with_blocks=linear)
        fk=fk_state(p.ref,{**self.base,**ev},np.zeros((self.n,69)))
        axes=fk['Q'][:,None]@fk['frames'];pos=fk['native_world']*p.ratio
        st=dict(axes=axes,pos=pos);R=fk['R'];O=fk['O']*p.ratio
        steel=O[:,:,None]+np.einsum('nfij,kj->nfki',R,p.mat)*p.ratio
        centres,_=p.mass.from_pose(fk);com=p.mass.com(centres)
        xyz=np.concatenate((pos,steel.reshape(self.n,-1,3),com[:,None]),axis=1)
        ft=batch_features(p.ref.binding,R,fk['O']);keep=np.isin(ft['semantics'],['runner','toe_pick'])
        z=ft['height'][:,:,keep];ind=z.argmin(2)
        local=np.take_along_axis(ft['local_point'][:,:,keep],ind[:,:,None,None],axis=2)[:,:,0]*p.ratio
        low=O+(R@local[:,:,:,None])[:,:,:,0]
        m=self.native;body=pos[m][:,LANDMARK]+np.einsum('ntij,ntj->nti',axes[m][:,LANDMARK],p.attach[self.frames])
        photo=np.concatenate([body,steel[m].reshape(len(m),8,3)],1)
        return xyz,photo,low[:,:,2],st,ev,R,O,local

    def system(self,c,linear):
        p=self.p;xyz,photo,h,st,ev,R,O,local=self.geometry(c,linear)
        x=xyz.reshape(self.n,-1);nfeat=xyz.shape[1];parts=[];mats=[];costs={}
        def add(name,v,J=None):
            scale=getattr(self,'factor_scales',{}).get(name,1.)
            r=np.asarray(v).ravel()*scale
            costs[name]=float(r@r)
            if linear:parts.append(r);mats.append(J.tocsr() if scale==1. else J.tocsr()*scale)
        if linear:
            n,g=self.n,len(self.group)
            blocks=ev['rotation_right_blocks'][:,:,np.maximum(self.group,0)].copy()
            if -1 in self.group:blocks[:,:,self.group.index(-1)]=ev['position_weights'][:,:,None,None]*np.eye(3)
            k=np.arange(g)*3;rows=np.arange(n)[:,None,None,None,None]*self.nd+k[None,None,:,None,None]+np.arange(3)[None,None,None,:,None]
            cols=ev['control_indices'][:,:,None,None,None]*self.nd+k[None,None,:,None,None]+np.arange(3)[None,None,None,None,:]
            M=sp.coo_matrix((blocks.ravel(),(np.broadcast_to(rows,blocks.shape).ravel(),np.broadcast_to(cols,blocks.shape).ravel())),shape=(n*self.nd,len(c.position_controls)*self.nd)).tocsr()[:,self.column_ids]
            M.eliminate_zeros()
            def jac(x,labels,rows):
                q=p.jac(x,labels,self.group,st,rows)
                return q
            def mapped(arr,rows):
                ids=(np.asarray(rows)[:,None]*self.nd+np.arange(self.nd)).ravel()
                return block_matrix(arr.reshape(len(rows),-1,self.nd))@M[ids]
            points=jac(xyz[:,:-1],self.labels,slice(None))
            centers=st['pos'][:,p.mass.ids]+np.einsum('nsij,sj->nsi',st['axes'][:,p.mass.ids],p.mass.offsets[:p.mass.count])
            shoe_centres=O+np.einsum('nfij,fj->nfi',R,p.mass.offsets[p.mass.count:])
            cj=jac(np.concatenate([centers,shoe_centres],1),list(p.mass.ids)+[7,8],slice(None))
            jx=mapped(np.concatenate([points,np.einsum('k,nkij->nij',p.mass.mass,cj)[:,None]],1),np.arange(self.n))
        for name,v,target,op,weights,valid in [
                ('pose_m',x,self.target.reshape(self.n,-1),None,self.weights_pos,np.ones(self.n,bool)),
                ('continuous_acc',self.d2@x,self.acc_target,self.d2,self.weights_acc,self.shot[2:]==self.shot[:-2]),
                ('continuous_jerk',self.d3@x,self.jerk_target,self.d3,self.weights_jerk,self.shot[3:]==self.shot[:-3])]:
            ws=(valid[:,None]*np.repeat(weights,3)).ravel()
            j=None
            if linear:
                j=jx if op is None else sp.kron(op,sp.eye(nfeat*3),format='csr')@jx
                j=j.multiply(ws[:,None])
            add(name,(v-target).ravel()*ws,j)
        # Contact height follows reviewed support. Other feet retain their previous clearance locally.
        reviewed=self.support
        desired=np.where(reviewed,0.,self.h0)
        wh=np.where(reviewed,1500.,np.where(h<0,700.,170.))
        if p.follow:wh=np.where(reviewed,22000.,np.where(h<0,8500.,350.))
        if self.focus:wh[:,0]=np.where(reviewed[:,0],4200.,wh[:,0])
        if self.turn_polish:wh[:,0]=np.where(reviewed[:,0],getattr(self,'turn_height',12000.),wh[:,0])
        if hasattr(self,'support_height_weight'):
            wh=np.where(reviewed,self.support_height_weight,wh)
        jh=None
        if linear:
            low=O+(R@local[:,:,:,None])[:,:,:,0];jh=mapped(jac(low,[7,8],slice(None))[:,:,2:3],np.arange(self.n))
        add('steel_height',(h-desired)*wh,jh.multiply(wh.ravel()[:,None]) if linear else None)
        if self.turn_polish:
            z=xyz[:,22:24,2];w=getattr(self,'turn_pitch',8500.)*reviewed[:,:1]*(z>.019)
            jz=jx[(np.arange(self.n)[:,None]*nfeat+np.array([22,23])).ravel()*3+2] if linear else None
            add('witnessed_runner_pitch',np.maximum(z-.019,0)*w,jz.multiply(w.ravel()[:,None]) if linear else None)
        # Same steel material point at both time samples; maintain good pre-existing support where present.
        for foot in (0,1):
            mid=np.flatnonzero(reviewed[1:-1,foot]&reviewed[:-2,foot]&reviewed[2:,foot])+1
            if not len(mid):continue
            fr=mid-1;to=mid+1;loc=local[mid,foot,:,None]
            lo=O[fr,foot]+(R[fr,foot]@loc)[:,:,0];hi=O[to,foot]+(R[to,foot]@loc)[:,:,0]
            head=R[mid,foot,:,0];norm=np.maximum(.15,np.linalg.norm(head[:,:2],axis=1));side=np.stack([-head[:,1],head[:,0],np.zeros(len(mid))],1)/norm[:,None]
            vel=(hi-lo)*(p.hz/2);scale=5. if self.focus else 28.
            if p.follow:scale=600.
            if self.turn_polish:scale=getattr(self,'turn_slip',95.)
            if hasattr(self,'slip_weight'):scale=self.slip_weight
            js=None
            if linear:
                jlo=jac(lo[:,None],[7+foot],fr)[:,0];jhi=jac(hi[:,None],[7+foot],to)[:,0]
                js=(mapped(np.einsum('ni,nij->nj',side,jhi)[:,None],to)-mapped(np.einsum('ni,nij->nj',side,jlo)[:,None],fr))*(p.hz/2)
                ds=np.zeros((len(mid),self.nd))
                def contact_witness(rot):
                    features=batch_features(p.ref.binding,rot[:,None],np.zeros((len(rot),1,3)))
                    pick=np.isin(features['semantics'],['runner','toe_pick'])
                    which=features['height'][:,0,pick].argmin(1)
                    return features['local_point'][:,0][:,pick][np.arange(len(rot)),which]*p.ratio
                if self.turn_polish or p.follow:
                    rocker=np.stack([(contact_witness(R[mid,foot]@_exp(axis))-contact_witness(R[mid,foot]@_exp(-axis)))/.0002 for axis in np.eye(3)*.0001],2)
                for s,j in enumerate(self.group):
                    if j<0 or not p.ancestor[7+foot,j]:continue
                    dv=np.cross(st['axes'][mid,j].swapaxes(1,2),head[:,None])
                    dsxy=np.stack([-dv[:,:,1],dv[:,:,0],np.zeros_like(dv[:,:,0])],2)
                    dsxy=(dsxy-side[:,None]*(dsxy*side[:,None]).sum(-1,keepdims=True))/norm[:,None,None]
                    ds[:,3*s:3*s+3]=(dsxy*vel[:,None]).sum(-1)
                    if self.turn_polish or p.follow:
                        dvel=(R[to,foot]-R[fr,foot])@rocker@(R[mid,foot].swapaxes(1,2)@st['axes'][mid,j])*(p.hz/2)
                        ds[:,3*s:3*s+3]+=np.einsum('ni,nij->nj',side,dvel)
                js=(js+mapped(ds[:,None],mid))*scale
            add(f'support_slip_{foot}',(side*vel).sum(1)*scale,js)
        nominal=project(self.cam,photo,self.scale);uv=nominal+self.proj_offset
        if self.turn_polish:
            from calibration.program_tracking.body_tracking.rebuild_exposure_body import moving_projection
            mask=np.abs(p.seconds[self.frames]-29.16)<.145
            ids=self.frames[mask]
            if not hasattr(self,'exposure_state'):
                times=p.ref.times[ids,None]+p.cam.readout_times(ids)[:,None]*np.linspace(-.5,.5,5)
                self.exposure_state=times,p.ref.at(times.ravel())
            times,extra=self.exposure_state
            e=evaluate_curve(c,times.ravel())
            sk=fk_state(p.ref,{**extra,**e},np.zeros((times.size,69)))
            shoe=sk['O'][:,0,None]+np.einsum('nij,kj->nki',sk['R'][:,0],p.mat)
            if p.boot_check:
                gear=p.ref.world({**extra,**e})['footwear'];collar=np.unique(p.ref.binding.packet()['collar'])
                cuff=gear['upper_local'][:,0,collar].mean(1)
                shoe[:,3]=gear['boot_O'][:,0]+np.einsum('nij,nj->ni',gear['boot_R'][:,0],cuff)
            uv[mask,17:21]=moving_projection(p.cam,shoe.reshape(len(times),5,4,3),ids)['uv']
        if linear:
            dj=jac(photo,LANDMARK+p.mat_labels,self.native)
            opt=np.stack([(project(self.cam,photo+u*.00001,self.scale)-nominal)/.00001 for u in np.eye(3)],axis=-1)
            jp=mapped(opt@dj,self.native)
        pw=np.full(uv.shape[:2],1.4);pw[:,17:]=2.1
        if hasattr(self,'knee_pixel_weight'):pw[:,13:15]*=self.knee_pixel_weight
        if p.impulses:pw*=12.
        if self.focus:pw[:,17:21]=.22
        # Reviewed previous spin/knee pixels are retained through nearby motion corrections.
        for sec in (76.8,159.08,175.72,177.54):
            pw[np.abs(self.time[self.native]-sec)<=.12]*=2.4
        ww=np.repeat(pw,2,axis=1).ravel()
        add('previous_projection',(uv-self.uv_previous).ravel()*ww,jp.multiply(ww[:,None]) if linear else None)
        use=self.kp_use&np.isfinite(self.kp).all(-1)
        ix,feat=np.where(use)
        res=uv[ix,feat]-self.kp[ix,feat]
        # Grossly uncertain machine landmarks supply only a weak bounded influence.
        strength=.75/np.maximum(1.,np.linalg.norm(self.uv_previous[ix,feat]-self.kp[ix,feat],axis=1)/7.)
        if p.follow:strength*=np.where(np.isin(feat,[11,12,13,14,15,16]),6.,3.)
        def select_pix(rr,ff):
            return jp[((rr*uv.shape[1]+ff)[:,None]*2+np.arange(2)).ravel()]
        add('observed_body',res*strength[:,None],select_pix(ix,feat).multiply(np.repeat(strength,2)[:,None]) if linear else None)
        for f,fr,ri,ii,loc,off in self.outlines:
            xw=O[ri,f,None]+np.einsum('nij,nkj->nki',R[ri,f],loc)
            u=project(self.cam[fr],xw,self.scale);est=np.einsum('ndi,di->nd',u+off,p.dirs)
            residual=est-p.extent[ii,f];limit=abs(p.previous_extent[ii,f]-p.extent[ii,f])+.25
            guard=np.sign(residual)*np.maximum(abs(residual)-limit,0.)
            jo=None
            if linear:
                opt=np.stack([(project(self.cam[fr],xw+v*.00001,self.scale)-u)/.00001 for v in np.eye(3)],axis=-1)
                jo=mapped(np.einsum('di,ndij->ndj',p.dirs,opt@jac(xw,[7+f]*12,ri)),ri)
            add(f'observed_outline_{f}',residual*1.7,jo*1.7 if linear else None)
            add(f'outline_guard_{f}',guard*4.,jo.multiply((4.*(abs(residual)>limit)).ravel()[:,None]) if linear else None)
        if len(self.bounds):
            rr,ff=self.target_row,self.target_feature;q=uv[rr,ff];b=self.bounds
            excess=q-np.clip(q,b[:,0],b[:,1]);bw=self.box_w[:,None]*2.
            if self.turn_polish:bw=bw*getattr(self,'turn_image',5.)
            jy=select_pix(rr,ff) if linear else None
            add('observed_steel_box',excess*bw,jy.multiply(((excess!=0)*bw).ravel()[:,None]) if linear else None)
            add('observed_steel_mid',(q-b.mean(1))*bw*.25,jy.multiply(np.repeat(bw*.25,2,axis=1).ravel()[:,None]) if linear else None)
        if len(self.anchors):
            rows=self.anchors;target=self.anchor_target;w=1.e6
            for k,j in enumerate(self.group):
                if j==-1:
                    dx=ev['P'][rows]-target['P'];drot=np.broadcast_to(np.eye(3),(len(rows),3,3))
                else:
                    dx=_log(target['rotations'][:,j].swapaxes(1,2)@ev['rotations'][rows,j])
                    drot=inverse_right_jacobian(dx)
                ja=None
                if linear:
                    shape=np.zeros((len(rows),3,self.nd));shape[:,:,3*k:3*k+3]=drot
                    ja=mapped(shape,rows)*w
                add(f'protected_pose_{j}',dx*w,ja)
        if linear:
            A=sp.vstack(mats,format='csr');return costs,A,np.concatenate(parts)
        return costs

    def fit(self,out,seq):
        c=self.curve;iteration=0;damping=25.;solver=CuDSS()
        while True:
            loss,J,r=self.system(c,True);total=sum(loss.values())
            H=(J.T@J+sp.eye(self.size,format='csr')*damping**2).tocsr();H.sort_indices();H.eliminate_zeros()
            mat=torch.sparse_csr_tensor(torch.as_tensor(H.indptr,dtype=torch.int32,device='cuda'),torch.as_tensor(H.indices,dtype=torch.int32,device='cuda'),torch.as_tensor(H.data,device='cuda'),size=H.shape)
            step,dev=solver.solve(mat,torch.as_tensor(-(J.T@r),device='cuda'));d=step.cpu().numpy().reshape(len(self.active),-1,3)
            d*=min(1.,.28/max(np.linalg.norm(d,axis=2).max(),1.e-10));accepted=False
            for alpha in (1.,.5,.25,.125,.0625,.03125,.015625):
                pos=c.position_controls.copy();rot=c.rotation_controls.copy()
                for k,j in enumerate(self.group):
                    if j==-1:pos[self.active]+=alpha*d[:,k]
                    else:rot[self.active,j]=rot[self.active,j]@_exp(alpha*d[:,k])
                trial=AbsoluteMotionCurve(c.knots,pos,rot,c.edge_reference_quaternion)
                try:trial.check_continuous_edge_update(c)
                except RotationChartDomainError as e:
                    log(out,'chart_rejection',window=seq,iteration=iteration,alpha=alpha,reason=str(e));continue
                result=self.system(trial,False);after=sum(result.values())
                if after<total:
                    c=trial;accepted=True;break
            gain=(total-after)/max(1.,total) if accepted else 0.
            log(out,'physical_step',window=seq,iteration=iteration,variables=self.size,normal_nnz=H.nnz,
                backend=dev['backend'],solve_seconds=dev['solve_seconds'],accepted=accepted,alpha=alpha,damping=damping,gain=gain,before=loss,after=result if accepted else loss)
            if not accepted or gain<.00008:break
            iteration+=1
        return c


def run(a):
    out=a.output;out.mkdir(exist_ok=True)
    screening=a.work/('residual_screen.json' if a.follow else 'screen.json')
    if a.impulses:screening=a.work/'impulse_screen.json'
    if a.screen:screening=a.screen.resolve()
    spec=json.loads(screening.read_text('utf8'))
    windows=spec['windows'];p=Programme(a)
    if a.impulses:assert digest(a.follow)==spec['candidate']
    log(out,'start',parent_sha256=p.identity,windows=len(windows),opening=POLICY)
    input_folder=a.follow.parent if a.impulses else a.parent
    doc=json.loads((input_folder/'source.json').read_text('utf8'))
    inp=a.programme/'fit_v11/acceleration_pixels_1119.json'
    review_key='subframe_impulse_review' if a.impulses else 'acceleration_review'
    doc[review_key]=dict(source_pixels=str(inp),source_pixels_sha256=digest(inp),
        screening=str(screening),screening_sha256=digest(screening),parent_sha256=p.identity)
    if a.follow:doc[review_key]['earlier_pass_sha256']=digest(a.follow)
    if a.boot_check:
        boot=a.programme/'fit_v11/turn_boot_1119.json'
        doc['acceleration_review']['boot_rim']=dict(path=str(boot),sha256=digest(boot))
        doc['acceleration_review']['turn_slip_weight']=a.turn_slip_weight
        doc['acceleration_review']['turn_image_weight']=a.turn_image_weight
    (out/'source.json').write_text(json.dumps(doc,ensure_ascii=False,separators=(',',':')),'utf8')
    ledger=out/'body_observations.npz'
    if not ledger.exists():shutil.copyfile(a.parent/ledger.name,ledger)
    nominal=100*p.ref.body.scale*np.ptp(p.ref.binding.surface.shaped[:,1])
    assert abs(nominal-153.)<.001
    checkpoint=out/'candidate.npz';done=0
    if a.follow:
        with np.load(a.follow) as z:
            assert json.loads(str(z['joint_source_fit_json']))['parent_sha256']==p.identity
            p.full=curve_from_packet(z)
    if checkpoint.exists():
        with np.load(checkpoint) as z:
            runinfo=json.loads(str(z['joint_source_fit_json']));assert runinfo['parent_sha256']==p.identity and str(z['source_evidence_sha256'])==digest(out/'source.json')
            done=runinfo['completed_intervals'];p.full=curve_from_packet(z)
    if a.polish:
        assert not done
        with np.load(a.polish) as zz:
            meta=json.loads(str(zz['joint_source_fit_json']))
            assert meta['parent_sha256']==p.identity and meta['completed_intervals']==len(windows)
            complete=curve_from_packet(zz)
        k=next(i for i,v in enumerate(windows) if v['first']<=373248<=v['last'])
        patch=Window(p,windows[k])
        patch.turn_polish=True
        patch.curve=local_curve(complete,patch.ix)
        patch.weights_acc[22:24]=3.2
        if a.final_turn:
            patch.weights_acc[22:24]=12.
            patch.turn_height=65000.
            patch.turn_slip=430.
            patch.turn_image=13.
        if a.boot_check:
            patch.turn_height=180000.
            patch.turn_slip=a.turn_slip_weight
            patch.turn_pitch=22000.
            patch.turn_image=a.turn_image_weight
        fitted=patch.fit(out,k)
        pos=complete.position_controls.copy();rot=complete.rotation_controls.copy()
        ix=patch.ix[patch.active];pos[ix]=fitted.position_controls[patch.active];rot[ix]=fitted.rotation_controls[patch.active]
        curve=AbsoluteMotionCurve(complete.knots,pos,rot,complete.edge_reference_quaternion)
        curve.check_continuous_edge_update(complete)
        meta.pop('contact',None)
        meta.update(turn_polish=True,final_turn=a.final_turn,boot_rim_review=a.boot_check,previous_stage_sha256=digest(a.polish))
        save(out,'candidate.npz',p.packet,curve,p.ref,meta)
        return
    order=sorted(range(len(windows)),key=lambda k:(not windows[k]['first']<=373248<=windows[k]['last'],k))
    for index in range(done,len(order)):
        k=order[index];row=windows[k];window=Window(p,row)
        if a.follow and window.focus:
            window.turn_polish=True
            window.weights_acc[22:24]=12.
        log(out,'physical_window',index=index,screen_id=k,seconds=[row['first']/12800,row['last']/12800],group=window.group,active_knots=len(window.active))
        c=window.fit(out,k);pos=p.full.position_controls.copy();rot=p.full.rotation_controls.copy()
        ix=window.ix[window.active];pos[ix]=c.position_controls[window.active];rot[ix]=c.rotation_controls[window.active]
        full=AbsoluteMotionCurve(p.full.knots,pos,rot,p.full.edge_reference_quaternion);full.check_continuous_edge_update(p.full);p.full=full
        # Save at each region boundary; independent windows can be resumed here.
        info=dict(stage='acceleration_refit',mode='fixed',nominal_cm=nominal,body_scale=p.ref.body.scale,
            camera='s14_boards_1118',ice='lane4_side_1118',camera_sha256=p.cam.info['state_sha256'],
            parent_sha256=p.identity,source_exposures=len(p.pts),completed_intervals=index+1,windows=len(order),source_pixels_sha256=digest(inp),
            physics_hz=p.hz,impulse_pass=a.impulses,coupled=a.coupled,previous_stage_sha256=digest(a.follow) if a.follow else None)
        save(out,'candidate.npz',p.packet,p.full,p.ref,info)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for key in ('parent','prepared','work','output','programme'):
        ap.add_argument('--'+key,type=lambda s:Path(s).resolve(),required=True)
    ap.add_argument('--polish',type=Path)
    ap.add_argument('--follow',type=Path)
    ap.add_argument('--observations',type=Path)
    ap.add_argument('--shared',type=Path)
    ap.add_argument('--final-turn',action='store_true')
    ap.add_argument('--boot-check',action='store_true')
    ap.add_argument('--turn-slip-weight',type=float,default=250.)
    ap.add_argument('--turn-image-weight',type=float,default=12.)
    ap.add_argument('--impulses',action='store_true')
    ap.add_argument('--screen',type=Path)
    ap.add_argument('--coupled',action='store_true')
    run(ap.parse_args())
