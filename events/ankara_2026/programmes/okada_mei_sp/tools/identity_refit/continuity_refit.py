"""Two-sided source and world trajectory factors on a single articulated programme spline."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy import sparse as sp
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import savgol_filter

from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve, RotationChartDomainError, _exp, _log
from calibration.program_tracking.body_tracking.absolute_motion_state import evaluate_curve, curve_from_packet
from calibration.program_tracking.body_tracking.body_gpu_linear import CuDSS
from calibration.program_tracking.body_tracking.skate_physics import fk_state, batch_features
from compare import bind,ranges
from continuity_tracks import spans
from joint_source_objective import material_points,LANDMARK
from opening_support import samples
from source_joint_refit import POLICY,log,save
from source_review import digest
from world_motion_refit import WorldMotion,block_matrix,differences,project


class Refit:
    jac=WorldMotion.jac
    transfer_factors=None
    restrict_to_blade_windows=True
    direct_centre_gain=1.
    outline_gain=1.
    source_path_factors=None

    def __init__(self,parent,prepared,ledger,tracks,programme,output,contours=None,blades=None,bearing=None):
        self.out=output
        ref,cam,_,_,packet=bind(prepared,parent/'source.json',parent/'candidate.npz')
        self.ref,self.cam,self.packet=ref,cam,packet
        self.ratio=ref.binding.ratio
        self.seed=ref.absolute_curve
        self.pts=ref.p['pts']
        self.t=np.arange(2*len(self.pts)-1)/100.
        np.testing.assert_allclose(self.t[::2],ref.times,atol=1.e-9,rtol=0)
        self.frame=np.arange(len(self.t))//2
        self.s=self.t+self.pts[0]/12800.
        self.clock=self.pts[0]+np.arange(len(self.t))*128
        self.mat=material_points(ref.binding)[[3,4,2,6]]
        self.labels=list(range(22))+[7]*4+[8]*4
        self.ancestor=np.eye(22,dtype=bool)
        for j in range(1,22):
            self.ancestor[j]|=self.ancestor[ref.body.parents[j]]
        self.base=ref.at(self.t)
        self.source=json.loads((parent/'source.json').read_text('utf8'))
        self.review=json.loads((programme/'action_timeline_1119.json').read_text('utf8'))
        self.contours=None
        self.blades=None
        self.bearing=None
        if bearing:
            with np.load(bearing) as z:
                self.bearing={k:z[k] for k in ('pts','bearing_rad','parent_sha','review_sha')}
            assert str(self.bearing['review_sha'])==digest(blades)
        if blades:
            self.blades=json.loads(blades.read_text('utf8'))
            if self.blades['source_sha256']!=self.review['source']['sha256']:raise ValueError('Blade source differs')
        if contours:
            with np.load(contours) as z:
                if str(z['parent'])!=digest(parent/'candidate.npz'):raise ValueError('Contour reference differs')
                self.contours={k:z[k] for k in ('frame','foot','local','normal','offset','weight','target')}
        with np.load(tracks) as d:
            np.testing.assert_array_equal(self.pts,d['pts'])
            assert str(d['source_sha256'])==self.review['source']['sha256']
            self.targets=d['target'];self.weights=d['weight'];self.amb=d['ambiguous']
            self.direct=d['direct'];self.bracket=d['envelopes']
        self.marks=json.loads((programme/'fit_v11/continuity_steel_1119.json').read_text('utf8'))['rows']
        extra=json.loads((programme/'fit_v11/action_glides_1119.json').read_text('utf8'))
        for row in extra['rows']:
            if row['role']=='fit' and row['feature'] in (3,4):
                box=np.asarray(row['box_px'])
                self.marks.append(dict(pts=row['pts'],foot=row['foot'],feature=row['feature'],role='fit',
                    uv=box.mean(0).tolist(),radius_px=float(np.max(np.ptp(box,axis=0))*.5+1)))
        self.support=np.zeros((len(self.t),2),bool)
        self.ground=np.zeros(len(self.t),bool)
        for row in self.review['support_interiors']:
            self.support[(self.clock>=row['first_pts'])&(self.clock<=row['last_pts']),row['foot']]=True
        for row in json.loads((programme/'fit_v11/action_ground_1119.json').read_text('utf8'))['intervals']:
            self.ground|=(self.clock>=row['first_pts'])&(self.clock<=row['last_pts'])
        with np.load(parent/'result.npz') as z:
            r=z['native_body_FK_world_R_mid'][:,LANDMARK]
            self.attach=np.einsum('ntji,ntj->nti',r,z['COCO_world_mid']-z['native22_world_mid'][:,LANDMARK])
            wrist=z['native22_world_mid'][:,20]
            self.palm=np.einsum('nji,nj->ni',z['native_body_FK_world_R_mid'][:,20],z['grasp_palm_world_mid']-wrist)
            self.grip_limit=np.maximum(.048,z['palm_to_segment_m_mid'])
            self.grip_segment=np.asarray(ref.grasp_geometry['segment_local_solver'])*self.ratio
        with np.load(ledger) as d:
            np.testing.assert_array_equal(self.pts,d['pts'])
            col=d['model_joint_ids'].argsort(1)
            self.body=np.take_along_axis(d['uv'],col[:,:,None],axis=1)
            self.use=np.take_along_axis(d['use'],col,axis=1)&np.isfinite(self.body).all(2)
            self.body=np.nan_to_num(self.body)
        with np.load(parent/'joint_source_measurements.npz') as z:
            assert str(z['candidate'])==digest(parent/'candidate.npz')
            self.bodyuv=z['uv'];shoe=z['shoe'];self.shoeuv=shoe[:,:,[3,4,2,6]]
            self.surface_center=(shoe[:,:,7:].max(2)+shoe[:,:,7:].min(2))*.5
        self.scale=cam.scale*self.ratio
        self.fixed=np.unique(self.seed.basis_sparse(samples(ref,POLICY)).indices)
        self.solver=CuDSS()
        self.parent=parent
        self.weights_src=self.use/np.maximum(1.,np.linalg.norm(self.bodyuv-self.body,axis=-1)/14.)
        # Lower-body anatomical identities lose precision in overlap; both physical
        # feet still follow the same rigid hardware and knee chains through the gap.
        self.weights_src[:,15:17]*=np.where(self.amb,.25,1.)[:,None]
        self.original=[];self.height=[];self.offset=[]
        for lo in range(0,len(self.t),160):
            ids=np.arange(lo,min(len(self.t),lo+160))
            xyz,h,photo,*_=self.geometry(self.seed,ids,False)
            self.original.extend(xyz);self.height.extend(h)
            k=ids[ids%2==0]//2
            self.offset.extend(np.concatenate([self.bodyuv[k],self.shoeuv[k].reshape(len(k),8,2)],1)-
                               project(self.cam.midpoint['values'][k],photo,self.scale))
        self.original=np.asarray(self.original);self.height=np.asarray(self.height);self.offset=np.asarray(self.offset)
        self.reference=self.motion_reference()
        # A regularizer at exposures alone has a null space on a nonuniform knot mesh.
        # Integrate the local correction field between *all* consecutive knots as well.
        times,weights=self.seed.derivative_quadrature()
        norm=np.sqrt(weights/.01)
        rows=[self.seed.basis_sparse(times,k).multiply((norm*w)[:,None]) for k,w in [(1,1.),(2,.12),(3,.0025)]]
        self.control_op=sp.vstack(rows,format='csr')
        self.control_gram=self.control_op.T@self.control_op

    def motion_reference(self):
        # Smooth the *world material trajectories*, using samples from both directions.
        # Fast sustained rotation and airborne motion use a shorter filter to keep their phase.
        fast=np.zeros(len(self.t))
        for lo,hi in [(28.90,29.40),(47.85,50.46),(77.44,78.44),(80.75,92.70),
                      (116.92,118.29),(138.24,139.40),(152.18,153.12),(155.9,165.7),(171.85,185.05)]:
            fast[(self.s>=lo)&(self.s<=hi)]=1
        fast=gaussian_filter1d(fast,5)[:,None,None]
        narrow=savgol_filter(self.original,13,3,axis=0)
        broad=savgol_filter(self.original,37,3,axis=0)
        obscured=gaussian_filter1d(self.amb[self.frame].astype(float),4)[:,None,None]
        longer=savgol_filter(self.original,49,3,axis=0)
        slow=broad+(longer-broad)*obscured*.7
        target=slow+(narrow-slow)*fast
        # Carry the same physical knee, ankle, rear blade, front blade and cuff from
        # both separated views. Interpolate in the moving pelvis frame so an athlete
        # turning through the gap does not cut straight across a world-space chord.
        Q=self.base['Q'];P=self.original[:,0]
        local=np.einsum('nji,nkj->nki',Q,self.original-P[:,None])
        correction=np.zeros_like(self.original)
        for foot in (0,1):
            columns=[4+foot,7+foot]+list(range(22+4*foot,26+4*foot))
            for a,b in np.unique(self.bracket[:,foot],axis=0):
                if a<0 or b-a<2 or b-a>33:continue
                i,j=2*a,2*b
                if np.max(fast[i:j+1])>.50:continue
                before=np.arange(max(0,i-6),i+1);after=np.arange(j,min(j+7,len(local)))
                if len(before)<3 or len(after)<3:continue
                va=np.polyfit(self.t[before]-self.t[i],local[before][:,columns].reshape(len(before),-1),1)[0].reshape(-1,3)
                vb=np.polyfit(self.t[after]-self.t[j],local[after][:,columns].reshape(len(after),-1),1)[0].reshape(-1,3)
                duration=self.t[j]-self.t[i];u=np.linspace(0.,1.,j-i+1)[:,None,None]
                path=(1-3*u*u+2*u**3)*local[i,columns]+(3*u*u-2*u**3)*local[j,columns]
                path+=duration*(u*(1-u)**2*va+u*u*(u-1)*vb)
                pred=P[i:j+1,None]+np.einsum('nij,nkj->nki',Q[i:j+1],path)
                delta=pred-target[i:j+1,columns]
                delta/=np.maximum(1.,np.linalg.norm(delta,axis=-1,keepdims=True)/.14)
                correction[i:j+1,columns]=delta*np.sin(np.pi*u)**2
        target+=.55*gaussian_filter1d(correction,4,axis=0)
        if self.bearing is not None:
            data=self.bearing;a,b=data['pts'][[0,-1]]/12800.
            use=(self.s>=a)&(self.s<=b)
            phi=np.interp(self.s[use],data['pts']/12800.,np.unwrap(data['bearing_rad']))
            phi=gaussian_filter1d(phi,2)
            orig=self.original[use,26:30];pivot=self.original[use,8,None]
            axis=orig[:,1]-orig[:,0]
            inc=phi-np.arctan2(axis[:,1],axis[:,0])
            rv=np.zeros((len(inc),3));rv[:,2]=inc
            rotated=pivot+np.einsum('nij,nkj->nki',_exp(rv),orig-pivot)
            transition=np.clip(np.minimum(self.s[use]-a,b-self.s[use])/.18,0.,1.)
            transition=(transition**3*(10.-15*transition+6*transition**2))[:,None,None]
            target[use,26:30]+=transition*(savgol_filter(rotated,23,3,axis=0)-target[use,26:30])
            self.heading=np.zeros(len(self.s));self.heading[use]=phi
            self.heading_weight=np.zeros(len(self.s));self.heading_weight[use]=transition[:,0,0]
        return target

    def geometry(self,curve,ids,linear):
        ev=evaluate_curve(curve,self.t[ids],with_blocks=linear)
        cached={k:self.base[k][ids] for k in ('P','Q','local_R','skate_relative_R') if k in self.base}
        state=fk_state(self.ref,{**cached,**ev},np.zeros((len(ids),69)))
        axes=state['Q'][:,None]@state['frames'];pos=state['native_world']*self.ratio
        R=state['R'];O=state['O']*self.ratio
        shoes=O[:,:,None]+np.einsum('nfij,kj->nfki',R,self.mat)*self.ratio
        xyz=np.concatenate((pos,shoes.reshape(len(ids),8,3)),axis=1)
        feat=batch_features(self.ref.binding,R,state['O'])
        steel=np.isin(feat['semantics'],['runner','toe_pick'])
        heights=feat['height'][:,:,steel];idx=heights.argmin(2)
        loc=np.take_along_axis(feat['local_point'][:,:,steel],idx[...,None,None],axis=2)[:,:,0]*self.ratio
        low=O+np.einsum('nfij,nfj->nfi',R,loc)
        mid=np.flatnonzero(ids%2==0);fi=ids[mid]//2
        body=pos[mid][:,LANDMARK]+np.einsum('ntij,ntj->nti',axes[mid][:,LANDMARK],self.attach[fi])
        photo=np.concatenate([body,shoes[mid].reshape(len(mid),8,3)],1)
        return xyz,low[:,:,2],photo,dict(pos=pos,axes=axes,R=R,O=O),ev,low

    def tile(self,c,group,start,end,linear):
        ids=np.arange(max(0,start-3),min(len(self.t),end+3))
        xyz,h,photo,state,ev,low=self.geometry(c,ids,linear)
        m=len(ids);v=xyz.shape[1];nd=3*len(group);core=(ids>=start)&(ids<end)
        native=np.flatnonzero((ids%2==0)&core);mid=np.flatnonzero(ids%2==0)
        f=ids[native]//2;selector=np.searchsorted(mid,native);photo=photo[selector]
        cam=self.cam.midpoint['values'][f]
        nom=project(cam,photo,self.scale);uv=nom+self.offset[f]
        values={};mats=[];rs=[]
        def add(name,res,J=None):
            res=np.asarray(res).ravel()
            if not np.isfinite(res).all():
                raise ValueError(f'Nonfinite {name} residual at tile {start}:{end}')
            values[name]=float(res@res)
            if linear:
                mats.append(J.tocsr());rs.append(res)
        if linear:
            controls=ev['control_indices']
            first,last=int(controls.min()),int(controls.max())+1
            blocks=ev['rotation_right_blocks'][:,:,np.maximum(group,0)].copy()
            if -1 in group:blocks[:,:,group.index(-1)]=ev['position_weights'][:,:,None,None]*np.eye(3)
            k=np.arange(len(group))*3
            rows=np.arange(m)[:,None,None,None,None]*nd+k[None,None,:,None,None]+np.arange(3)[None,None,None,:,None]
            cols=(controls-first)[:,:,None,None,None]*nd+k[None,None,:,None,None]+np.arange(3)[None,None,None,None,:]
            chain=sp.coo_matrix((blocks.ravel(),(np.broadcast_to(rows,blocks.shape).ravel(),np.broadcast_to(cols,blocks.shape).ravel())),
                                shape=(m*nd,(last-first)*nd)).tocsr()
            chain.eliminate_zeros()
            def mapped(pts,labels,idx):
                local=self.jac(pts,labels,group,state,idx)
                keys=(idx[:,None]*nd+np.arange(nd)).ravel()
                return block_matrix(local.reshape(len(idx),-1,nd))@chain[keys]
            Jxyz=mapped(xyz,self.labels,np.arange(m))
            dproj=np.stack([(project(cam,photo+axis*1.e-5,self.scale)-nom)*1.e5 for axis in np.eye(3)],axis=-1)
            local=self.jac(photo,LANDMARK+[7]*4+[8]*4,group,state,native)
            keys=(native[:,None]*nd+np.arange(nd)).ravel()
            Juv=block_matrix((dproj@local).reshape(len(f),-1,nd))@chain[keys]
            def selected(J,idx,feat,dim,features):
                return J[((idx*features+feat)[:,None]*dim+np.arange(dim)).ravel()]
        else:first=last=0
        target=self.reference[ids];diff=xyz-target
        # Express acceleration and jerk in fixed material points. The split between
        # tiles only changes matrix assembly, including every cross-tile difference once.
        importance=np.ones(v);importance[[0,4,5,7,8,9,18,19,20,21]]=1.3;importance[22:]=1.65
        for degree,name,scale in [(0,'world_position',65.),(1,'world_velocity',8.),(2,'world_acceleration',1.12),(3,'world_jerk',.018)]:
            preserve_derivatives=getattr(self,'material_derivative_weights',None)
            delta=diff
            if preserve_derivatives is not None and degree>=1:
                scale=preserve_derivatives[degree-1]
                delta=xyz-self.original[ids]
            op=sp.eye(m,format='csr') if degree==0 else differences(m,degree,.01)
            where=core[:m-degree]
            op=op[where];w=np.repeat(importance*scale,3)
            residual=(op@delta.reshape(m,-1))*w
            J=None
            if linear:J=(sp.kron(op,sp.eye(v*3),format='csr')@Jxyz).multiply(np.tile(w,op.shape[0])[:,None])
            add(name,residual,J)
        # The admitted anatomical pixels and actual separated shoe contours anchor the
        # sequence. At an occlusion the two-sided estimate has its own lower weight.
        ow=self.weights_src[f]*np.r_[np.full(11,1.3),np.full(6,2.0)]
        if self.contours is not None:
            ow*=2.5
            ow[:,13:15]*=1.8
        J=None
        if linear:
            body_rows=(np.arange(len(f))[:,None]*50+np.arange(34)).ravel()
            J=Juv[body_rows].multiply(np.repeat(ow.ravel(),2)[:,None])
        add('source_body',(uv[:,:17]-self.body[f])*ow[:,:,None],J)
        drift=uv-np.concatenate([self.bodyuv[f],self.shoeuv[f].reshape(len(f),8,2)],1)
        if self.source_path_factors is not None:
            self.source_path_factors(f,uv,drift,add,Juv if linear else None)
        guard=np.ones((len(f),25))
        guard[:,:17]=.75;guard[:,17:]=np.where(self.amb[f],.45,1.0)[:,None]
        if self.contours is not None:
            guard[:,13:15]*=3.5
            held=(self.s[ids[native]]>=86.6)&(self.s[ids[native]]<=92.32)
            guard[np.ix_(held,[7,9])]*=4.
        add('retain_image',drift*guard[:,:,None],Juv.multiply(np.repeat(guard.ravel(),2)[:,None]) if linear else None)
        if self.contours is not None:
            datum=self.contours
            lo,hi=np.searchsorted(datum['frame'],[f[0],f[-1]+1])
            for foot in (0,1):
                use=np.flatnonzero(datum['foot'][lo:hi]==foot)+lo
                if not len(use):continue
                fr=datum['frame'][use];sel=fr*2-ids[0]
                world=state['O'][sel,foot]+np.einsum('nij,nj->ni',state['R'][sel,foot],datum['local'][use])
                camera=self.cam.midpoint['values'][fr]
                uv0=project(camera,world[:,None],self.scale)[:,0]
                normal=datum['normal'][use]
                residual=np.sum(normal*(uv0+datum['offset'][use]-datum['target'][use]),axis=1)
                weight=datum['weight'][use]*2.2*self.outline_gain
                J=None
                if linear:
                    image_deriv=np.stack([(project(camera,(world+dx*1.e-5)[:,None],self.scale)[:,0]-uv0)*1.e5 for dx in np.eye(3)],axis=-1)
                    normal_deriv=np.einsum('ni,nij->nj',normal,image_deriv)
                    J=(block_matrix(normal_deriv[:,None])@mapped(world[:,None],[7+foot],sel)).multiply(weight[:,None])
                add('visible_shoe_arc_'+str(foot),residual*weight,J)
            if held.any():
                idx=native[held];fr=f[held]
                palm=state['pos'][idx,20]+np.einsum('nij,nj->ni',state['axes'][idx,20],self.palm[fr])
                ends=state['O'][idx,0,None]+np.einsum('nij,kj->nki',state['R'][idx,0],self.grip_segment)
                vec=ends[:,1]-ends[:,0]
                u=np.clip(np.sum((palm-ends[:,0])*vec,axis=1)/np.sum(vec*vec,axis=1),0,1)
                nearest=ends[:,0]+u[:,None]*vec
                gap=palm-nearest;dist=np.maximum(1.e-8,np.linalg.norm(gap,axis=1))
                excess=np.maximum(0.,dist-self.grip_limit[fr]);weight=2600.
                J=None
                if linear:
                    normal=gap/dist[:,None]*((excess>0)*weight)[:,None]
                    J=block_matrix(normal[:,None])@(mapped(palm[:,None],[20],idx)-mapped(nearest[:,None],[7],idx))
                add('grasp_distance_guard',excess*weight,J)
        for foot in range(2):
            # Move the source-aligned silhouette centre with the sole/cuff midpoint.
            # Its archived five-node offset is retained; verify the full moving contour after fitting.
            a,b=17+4*foot+2,17+4*foot+3
            before=(self.shoeuv[f,foot,2]+self.shoeuv[f,foot,3])*.5
            pred=(uv[:,a]+uv[:,b])*.5+self.surface_center[f,foot]-before
            offset=pred-self.targets[f,foot]
            amount=self.weights[f,foot]*2.6
            amount*=np.where(self.direct[f,foot],self.direct_centre_gain,1.)
            amount/=np.maximum(1.,np.linalg.norm(self.surface_center[f,foot]-self.targets[f,foot],axis=1)/28.)
            J=None
            if linear:
                ix=np.arange(len(f))
                J=(selected(Juv,ix,a,2,25)+selected(Juv,ix,b,2,25))*.5
                J=J.multiply(np.repeat(amount,2)[:,None])
            add('two_sided_shoe_'+str(foot),offset*amount[:,None],J)
        rows=[q for q in self.marks if q['role']=='fit' and self.pts[f[0]]<=q['pts']<=self.pts[f[-1]]]
        if rows:
            idx=np.array([np.searchsorted(self.pts[f],q['pts']) for q in rows]);feat=np.array([17+4*q['foot']+q['feature']-3 for q in rows])
            r=uv[idx,feat]-np.array([q['uv'] for q in rows]);tol=np.array([q['radius_px'] for q in rows])[:,None]
            excess=r-np.clip(r,-tol,tol)
            add('steel_pixels',excess*4.,selected(Juv,idx,feat,2,25).multiply((4.*(excess!=0)).ravel()[:,None]) if linear else None)
        if self.blades:
            for kind in ('both_ends_in_region','directed_ends'):
                qq=[q for q in self.blades['rows'] if q['role']=='fit' and q['kind']==kind and self.pts[f[0]]<=q['pts']<=self.pts[f[-1]]]
                if not qq:continue
                ii=np.repeat([np.searchsorted(self.pts[f],q['pts']) for q in qq],2)
                ff=np.repeat([17+4*q['foot'] for q in qq],2)+np.tile([0,1],len(qq))
                pred=uv[ii,ff]
                if kind=='both_ends_in_region':
                    bounds=np.repeat(np.asarray([q['box'] for q in qq]),2,axis=0)
                    residual=pred-np.clip(pred,bounds[:,0],bounds[:,1])
                else:
                    delta=pred-np.asarray([q['uv'] for q in qq]).reshape(-1,2)
                    tol=np.repeat([q['radius_px'] for q in qq],2)[:,None]
                    residual=delta-np.clip(delta,-tol,tol)
                weight=32.
                add(kind,weight*residual,selected(Juv,ii,ff,2,25).multiply((weight*(residual!=0)).ravel()[:,None]) if linear else None)
        if self.bearing is not None:
            select=np.flatnonzero(core&(self.heading_weight[ids]>0))
            if len(select):
                axis=xyz[select,27,:2]-xyz[select,26,:2]
                angle=np.arctan2(axis[:,1],axis[:,0])-self.heading[ids[select]]
                angle=np.arctan2(np.sin(angle),np.cos(angle))
                width=np.deg2rad(7.)
                residual=angle-np.clip(angle,-width,width)
                weight=self.heading_weight[ids[select]]*650.
                J=None
                if linear:
                    gradient=np.c_[-axis[:,1],axis[:,0],np.zeros(len(select))]/np.maximum(.001,(axis*axis).sum(1))[:,None]
                    normal=gradient*(weight*(residual!=0))[:,None]
                    J=block_matrix(normal[:,None])@(selected(Jxyz,select,27,3,v)-selected(Jxyz,select,26,3,v))
                add('continuous_source_bearing',weight*residual,J)
        ix=np.flatnonzero(core);sup=self.support[ids[ix]].copy();lower=h[ix].argmin(1)
        grd=self.ground[ids[ix]];sup[np.arange(len(ix))[grd],lower[grd]]=True
        original_h=self.height[ids[ix]]
        # Preserve held rotational contacts and do not make existing penetrations worse.
        floor=np.minimum(-.002,original_h)
        wanted=np.where(sup,np.clip(h[ix],-.002,np.maximum(.002,np.maximum(original_h,0)*.55)),np.maximum(h[ix],floor))
        dh=h[ix]-wanted;strength=np.where(sup,2600.,1700.)
        J=None
        if linear:
            J=mapped(low[ix],[7,8],ix)[np.arange(len(ix)*2)*3+2].multiply((strength*(dh!=0)).ravel()[:,None])
        add('ice_clearance',dh*strength,J)
        # Interior boot centreline witnesses. A projected crossing can pass in
        # depth or height; the penalty only acts when the two inner volumes coincide.
        frac=np.linspace(.18,.82,6)
        coeff=np.stack([1.-frac,frac,np.full_like(frac,-.32),np.full_like(frac,.32)],axis=1)
        boots=xyz[ix,22:].reshape(len(ix),2,4,3)
        inside=np.einsum('pk,nfkj->nfpj',coeff,boots)
        gap=inside[:,0,:,None]-inside[:,1,None,:]
        dist=np.linalg.norm(gap,axis=-1)
        pair=dist.reshape(len(ix),-1).argmin(1);l,r=np.unravel_index(pair,dist.shape[1:])
        separation=dist[np.arange(len(ix)),l,r]
        deficit=np.minimum(0.,separation-.052)
        J=None
        if linear:
            direction=gap[np.arange(len(ix)),l,r]/np.maximum(separation,1.e-8)[:,None]
            J=sp.csr_matrix((len(ix),Jxyz.shape[1]))
            for k in range(4):
                for foot,pick,sign in [(0,l,1.),(1,r,-1.)]:
                    feature=22+4*foot+k
                    grad=sign*coeff[pick,k,None]*direction
                    J+=block_matrix(grad[:,None,:])@selected(Jxyz,ix,feature,3,v)
            J=J.multiply((950.*(deficit<0))[:,None])
        add('inner_boot_separation',deficit*950.,J)
        if self.transfer_factors is not None:
            self.transfer_factors(ids,core,xyz,h,low,state,add,
                                  mapped if linear else None)
        if not linear:return values
        J=sp.vstack(mats,format='csr');r=np.concatenate(rs)
        normal=(J.T@J).tocoo();columns=np.arange(first*nd,last*nd)
        return values,normal.row+first*nd,normal.col+first*nd,normal.data,columns,np.asarray(J.T@r)

    def system(self,c,group,linear):
        nd=len(group)*3;size=len(c.position_controls)*nd
        values={};rr=[];cc=[];vv=[];grad=np.zeros(size)
        for a in range(0,len(self.t),180):
            if self.restrict_to_blade_windows and self.blades and not any(self.s[a]<=hi+1.15 and self.s[min(len(self.t)-1,a+179)]>=lo-1.15 for lo,hi in self.blades['intervals']):
                continue
            part=self.tile(c,group,a,min(a+180,len(self.t)),linear)
            costs=part[0] if linear else part
            for key,val in costs.items():values[key]=values.get(key,0.)+val
            if linear:
                _,row,col,value,cols,g=part;rr.append(row);cc.append(col);vv.append(value);grad[cols]+=g
        if not linear:return values
        H=sp.coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(size,size)).tocsr()
        return values,H,grad

    def fit(self,c,group,name):
        size=len(c.position_controls)*3*len(group);keep=np.ones((len(c.position_controls),len(group)*3),bool)
        keep[self.fixed]=False
        # At numerically coincident knots the integrated jerk has effectively
        # equality-constrained tangent columns. Preserve the archived controls
        # at those seven sub-clock seams instead of subtracting 1e20-scale terms.
        knots=np.unique(c.knots[3:-3]);width=np.diff(knots)
        coincident=width<=64*np.spacing(np.maximum(1.,abs(knots[:-1])))
        if coincident.any():
            probes=knots[:-1][coincident]+width[coincident]*.5
            keep[np.unique(c.basis_sparse(probes).indices)]=False
        # Freeze the coordinates of the archived left grasp arm during the observed grasp.
        centres=(c.knots[1:-3]+c.knots[2:-2]+c.knots[3:-1])/3+self.s[0]
        if self.restrict_to_blade_windows and self.blades:
            local=np.logical_or.reduce([(centres>=a-.75)&(centres<=b+.75) for a,b in self.blades['intervals']])
            keep[~local]=False
        for joint in (16,18):
            if joint in group:
                j=group.index(joint);keep[(centres>=86.45)&(centres<=92.48),3*j:3*j+3]=False
        active=np.flatnonzero(keep.ravel())
        D=sp.diags([np.ones(len(centres)-2),-2*np.ones(len(centres)-2),np.ones(len(centres)-2)],[0,1,2],shape=(len(centres)-2,len(centres)),format='csr')
        stabilize=sp.kron(D.T@D,sp.eye(len(group)*3,format='csr'),format='csr')
        control=sp.kron(self.control_gram,sp.eye(len(group)*3,format='csr'),format='csr')
        def displacement(curve):
            fields=[]
            for joint in group:
                fields.append(curve.position_controls-self.seed.position_controls if joint==-1 else
                    _log(self.seed.rotation_controls[:,joint].swapaxes(-1,-2)@curve.rotation_controls[:,joint]))
            return np.stack(fields,axis=1).reshape(len(centres),-1)
        def penalty(curve):
            diff=self.control_op@displacement(curve)
            return float(np.sum(diff*diff))
        it=0
        while True:
            log(self.out,'linearize',phase=name,iteration=it,group=group)
            values,H,grad=self.system(c,group,True)
            values['continuous_control_change']=penalty(c)
            total=sum(values.values())
            # Penalize only steps in poorly observed rotational directions. All absolute
            # trajectory evidence is re-evaluated nonlinearly after each trial.
            grad+=control@displacement(c).ravel()
            H=(H+control+stabilize*8000.+sp.eye(size,format='csr')*2400.)[active][:,active].tocsr()
            H.eliminate_zeros()
            scale=1./np.sqrt(H.diagonal())
            H=H.multiply(scale[:,None]).multiply(scale[None,:]).tocsr()
            rhs=-grad[active]*scale
            log(self.out,'normal_ready',phase=name,iteration=it,variables=len(rhs),nnz=H.nnz,loss=total)
            solved,seconds=self.linear_step(H,rhs,len(group)*3)
            step=np.zeros(size);step[active]=solved*scale;step=step.reshape(len(centres),len(group),3)
            del H
            # Bound rotational retraction and retain a descent direction for large outliers.
            magnitude=np.linalg.norm(step,axis=2)
            step/=np.maximum(1.,maximum_filter1d(magnitude.max(1),size=31,mode='nearest')/.38)[:,None,None]
            for alpha in (1.,.5,.25,.125,.0625):
                positions=c.position_controls.copy();rot=c.rotation_controls.copy()
                for j,joint in enumerate(group):
                    if joint==-1:positions+=alpha*step[:,j]
                    else:rot[:,joint]=rot[:,joint]@_exp(alpha*step[:,j])
                trial=AbsoluteMotionCurve(c.knots,positions,rot,c.edge_reference_quaternion)
                try:trial.check_continuous_edge_update(c)
                except RotationChartDomainError:continue
                new=self.system(trial,group,False);new['continuous_control_change']=penalty(trial);loss=sum(new.values())
                if loss<total:break
            else:
                log(self.out,'no_descent',phase=name,iteration=it,loss=values)
                break
            c=trial;gain=(total-loss)/max(1.,total)
            log(self.out,'accepted_motion',phase=name,iteration=it,gain=gain,step_scale=alpha,
                before=values,after=new,solve_seconds=seconds,active=len(active))
            self.checkpoint(c)
            # Stop a block update when the current quadratic no longer changes the
            # programme objective materially. Resume from the last complete candidate.
            if gain<.002:break
            it+=1
        return c

    def linear_step(self,H,rhs,nd):
        """Schwarz sweeps solve one shared normal system, with residuals across every boundary."""
        x=np.zeros_like(rhs);elapsed=0.;last=np.inf
        length=384*nd;halo=24*nd
        chunks=[(max(0,a-halo),min(len(x),a+length+halo)) for a in range(0,len(x),length)]
        norm=max(np.linalg.norm(rhs),1.e-12)
        residual=rhs.copy();sweep=0
        while True:
            for lo,hi in chunks:
                local=H[lo:hi,lo:hi].tocsr();local.sort_indices()
                mat=torch.sparse_csr_tensor(torch.as_tensor(local.indptr,dtype=torch.int32,device='cuda'),
                    torch.as_tensor(local.indices,dtype=torch.int32,device='cuda'),torch.as_tensor(local.data,device='cuda'),size=local.shape)
                update,dev=self.solver.solve(mat,torch.as_tensor(residual[lo:hi],device='cuda'))
                step=update.cpu().numpy();x[lo:hi]+=step;elapsed+=dev['wall_seconds']
                # The normal system is banded. Include all actual couplings, including
                # those across cuts and occlusions, in the next subproblem's RHS.
                rows=H[lo:hi];left=int(rows.indices.min());right=int(rows.indices.max())+1
                residual[left:right]-=rows[:,left:right].T@step
            residual=rhs-H@x
            rel=float(np.linalg.norm(residual)/norm)
            if not np.isfinite(rel):
                raise FloatingPointError('Nonfinite coupled linear residual')
            log(self.out,'linear_sweep',sweep=sweep,residual_ratio=rel,device_seconds=elapsed)
            if rel<.002 or rel>=last*.995:break
            last=rel;sweep+=1;chunks.reverse()
        return x,elapsed

    def checkpoint(self,c):
        changed=np.any(c.position_controls!=self.seed.position_controls,axis=1)|np.any(c.rotation_controls!=self.seed.rotation_controls,axis=(1,2,3))
        bs=c.basis_sparse(self.ref.times)[:,changed];bs.eliminate_zeros()
        intervals=[[x['first_pts'],x['last_pts']] for x in ranges(bs.getnnz(axis=1)>0,self.pts)]
        save(self.out,'candidate.npz',self.packet,c,self.ref,dict(stage='source_continuity_refit',
            parent_sha256=digest(self.parent/'candidate.npz'),changed_ranges_pts=intervals,physics_hz=100))


def run(parent,prepared,ledger,tracks,programme,output,warm=None,contours=None,blades=None,bearing=None):
    output.mkdir(parents=True,exist_ok=True)
    log(output,'start',parent=str(parent),tracks=str(tracks),material_hz=100)
    r=Refit(parent,prepared,ledger,tracks,programme,output,contours,blades,bearing)
    r.source['continuity_revision']=dict(parent_sha256=digest(parent/'candidate.npz'),tracks=str(tracks),
        tracks_sha256=digest(tracks),steel_sha256=digest(programme/'fit_v11/continuity_steel_1119.json'))
    if contours:
        r.source['continuity_revision'].update(contours_sha256=digest(contours),warm_sha256=digest(warm/'candidate.npz'))
        with np.load(contours) as z:
            contour_parent=str(z['warm'])
        if blades:
            prior=json.loads((warm/'source.json').read_text('utf8'))['continuity_revision']
            assert prior['contours_sha256']==digest(contours)
            if bearing:
                assert str(r.bearing['parent_sha'])==digest(warm/'candidate.npz')
                r.source['continuity_revision']['bearing_sha256']=digest(bearing)
            else:
                assert prior['parent_sha256']==digest(parent/'candidate.npz')
                assert prior['tracks_sha256']==digest(tracks)
                assert prior['warm_sha256']==contour_parent or 'blade_sha256' in prior
            r.source['continuity_revision']['blade_sha256']=digest(blades)
        else:assert contour_parent==digest(warm/'candidate.npz')
    (output/'source.json').write_text(json.dumps(r.source,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    c=r.seed
    if warm:
        with np.load(warm/'candidate.npz') as z:c=curve_from_packet(z)
    if bearing:
        # The former shoe solution took the opposite depth branch between two narrow
        # source silhouettes. Warm-start the local ankle twist on the shorter arc
        # between the surrounding orientations, then refit the whole right leg.
        centres=(c.knots[1:-3]+c.knots[2:-2]+c.knots[3:-1])/3+r.s[0]
        left=np.searchsorted(centres,76.24);right=np.searchsorted(centres,76.76)
        sel=np.arange(left,right+1);u=(centres[sel]-centres[left])/(centres[right]-centres[left])
        rot=c.rotation_controls.copy()
        for joint in (5,8):
            R0=rot[left,joint];step=_log(R0.T@rot[right,joint])
            goal=R0@_exp(u[:,None]*step)
            taper=np.minimum(1.,np.minimum(u,1-u)*5.)
            taper=taper*taper*(3.-2*taper)
            rot[sel,joint]=rot[sel,joint]@_exp(_log(rot[sel,joint].swapaxes(-1,-2)@goal)*taper[:,None])
        trial=AbsoluteMotionCurve(c.knots,c.position_controls,rot,c.edge_reference_quaternion)
        trial.check_continuous_edge_update(c);c=trial
    stages=[('legs',[-1,0,1,2,4,5,7,8]),('torso_arms',[3,6,9,12,13,14,16,17,18,19]),('coupled_legs',[-1,0,1,2,4,5,7,8])]
    if blades:stages=[('visible_blade_direction',[1,2,4,5,7,8])]
    for name,group in stages:
        c=r.fit(c,group,name)
    log(output,'complete',path=str(output/'candidate.npz'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('parent','prepared','ledger','tracks','programme','output'):
        parser.add_argument(field,type=lambda p:Path(p).resolve())
    for field in ('warm','contours','blades','bearing'):parser.add_argument('--'+field,type=lambda p:Path(p).resolve())
    run(**vars(parser.parse_args()))
