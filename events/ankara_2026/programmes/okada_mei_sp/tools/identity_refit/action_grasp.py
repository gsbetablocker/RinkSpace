"""Refit an observed held-skate phase with the source-visible arm and finite grip region."""
import numpy as np
from scipy import sparse as sp

from acceleration_refit import Window, local_curve
from calibration.program_tracking.body_tracking.absolute_motion_curve import greville_times
from calibration.program_tracking.body_tracking.absolute_motion_state import evaluate_curve
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from calibration.program_tracking.body_tracking.spin_grasp_factors import palm_local
from world_motion_refit import block_matrix, differences, project


class GraspWindow:
    fit = Window.fit

    def __init__(self, programme, episode):
        self.p = p = programme
        if episode['hand'] != 'left' or episode['foot'] != 0:
            raise ValueError('The registered rear under-sole grip describes the left hand and left skate')
        self.group = [16, 18]
        self.nd = 6
        self.radius = episode['palm_region_allowance_m']
        centres = p.pts[0]+12800*greville_times(p.full.knots)
        movable = np.flatnonzero((centres >= episode['first']-5120) & (centres <= episode['last']+5120))
        self.ix = np.arange(movable[0]-8, movable[-1]+9)
        self.active = movable-self.ix[0]
        self.curve = local_curve(p.full,self.ix)
        self.size = len(movable)*self.nd
        self.cols = (self.active[:,None]*self.nd+np.arange(self.nd)).ravel()
        self.frames = np.flatnonzero((p.pts >= centres[movable[0]]-1280) & (p.pts <= centres[movable[-1]]+1280))
        self.t = p.ref.times[self.frames]
        self.held = (p.pts[self.frames]>=episode['first']) & (p.pts[self.frames]<=episode['last'])
        self.base = p.ref.at(self.t)
        self.camera = p.cam.midpoint['values'][self.frames]
        self.scale = p.cam.scale*p.ratio
        self.segment = np.array(p.ref.grasp_geometry['segment_local_solver'])
        self.patch = p.ref.grasp_geometry['palm_patches']['left']
        self.orig, _, initial_state, _ = self.geometry(self.curve,False)
        self.original_reach = np.linalg.norm(self.orig[:,1]-initial_state['pos'][:,16],axis=1)
        self.prior_uv = p.body_uv[self.frames][:,[7,9]]
        self.offset = self.prior_uv-project(self.camera,self.orig[:,:2],self.scale)
        order = np.argsort(p.ledger['model_joint_ids'][self.frames],axis=1)[:,[7,9]]
        self.target = np.take_along_axis(p.ledger['uv'][self.frames],order[:,:,None],axis=1)
        self.use = np.take_along_axis(p.ledger['use'][self.frames],order,axis=1) & np.isfinite(self.target).all(2)
        self.target = np.nan_to_num(self.target)
        self.d2 = differences(len(self.t),2,.02)
        self.d3 = differences(len(self.t),3,.02)

    def geometry(self,curve,linear):
        p=self.p
        ev=evaluate_curve(curve,self.t,with_blocks=linear)
        state=fk_state(p.ref,{**self.base,**ev},np.zeros((len(self.t),69)))
        axes=state['Q'][:,None]@state['frames']
        pos=state['native_world']*p.ratio
        elbow_wrist=pos[:,[18,20]]+np.einsum('nkij,nkj->nki',axes[:,[18,20]],p.attach[self.frames][:,[7,9]])
        palm=(state['P']+np.einsum('nij,nj->ni',state['Q'],palm_local(p.ref,state,self.patch)))*p.ratio
        points=np.concatenate([elbow_wrist,palm[:,None]],axis=1)
        ends=(state['O'][:,0,None]+np.einsum('nij,kj->nki',state['R'][:,0],self.segment))*p.ratio
        return points, ends, dict(pos=pos,axes=axes), ev

    def system(self,curve,linear):
        p=self.p
        pts,ends,st,ev=self.geometry(curve,linear)
        n=len(self.t)
        costs={}; mats=[]; residuals=[]
        def add(name,v,j=None):
            r=v.ravel();costs[name]=float(r@r)
            if linear:
                residuals.append(r);mats.append(j.tocsr())
        if linear:
            blocks=ev['rotation_right_blocks'][:,:,self.group]
            k=np.arange(2)*3
            rows=np.arange(n)[:,None,None,None,None]*self.nd+k[None,None,:,None,None]+np.arange(3)[None,None,None,:,None]
            cols=ev['control_indices'][:,:,None,None,None]*self.nd+k[None,None,:,None,None]+np.arange(3)[None,None,None,None,:]
            chain=sp.coo_matrix((blocks.ravel(),(np.broadcast_to(rows,blocks.shape).ravel(),np.broadcast_to(cols,blocks.shape).ravel())),
                                shape=(n*self.nd,len(curve.position_controls)*self.nd)).tocsr()[:,self.cols]
            tangent=p.jac(pts,[18,20,20],self.group,st,slice(None))
            J=block_matrix(tangent.reshape(n,9,self.nd))@chain
        w=pts[:,2];a=ends[:,0];u=ends[:,1]-a
        frac=np.clip(np.sum((w-a)*u,axis=1)/np.sum(u*u,axis=1),0,1)
        nearest=a+frac[:,None]*u;gap=w-nearest
        dist=np.maximum(1e-10,np.linalg.norm(gap,axis=1));over=np.maximum(dist-self.radius,0)
        gp=None
        if linear:
            direction=np.where((over>0)[:,None],gap/dist[:,None],0)
            gp=(block_matrix(np.einsum('ni,nij->nj',direction,tangent[:,2])[:,None])@chain)[self.held]
        add('held_palm_to_finite_blade',over[self.held]*450.,gp*450. if linear else None)
        arm=pts[:,1]-st['pos'][:,16]
        reach=np.linalg.norm(arm,axis=1)
        shortening=np.maximum(0.,self.original_reach-reach-.01)
        span_jac=None
        if linear:
            normal=-arm/reach[:,None]*(shortening>0)[:,None]
            span_jac=block_matrix(np.einsum('ni,nij->nj',normal,tangent[:,1])[:,None])@chain
        add('preserve_extended_arm',shortening*500.,span_jac*500. if linear else None)
        nominal=project(self.camera,pts[:,:2],self.scale);uv=nominal+self.offset
        if linear:
            opt=np.stack([(project(self.camera,pts[:,:2]+axis*1.e-5,self.scale)-nominal)*1.e5 for axis in np.eye(3)],axis=-1)
            JP=block_matrix((opt@tangent[:,:2]).reshape(n,4,self.nd))@chain
        add('retain_arm_pixels',(uv-self.prior_uv)*3.,JP*3. if linear else None)
        photo=(uv-self.target)
        weight=self.use/np.maximum(1.,np.linalg.norm(self.prior_uv-self.target,axis=-1)/10)
        add('observed_arm',photo*weight[:,:,None],JP.multiply(np.repeat(weight.ravel(),2)[:,None]) if linear else None)
        diff=(pts-self.orig).reshape(n,9)
        for key,op,weight in [('arm_displacement',None,22.),('arm_acceleration',self.d2,.85),('arm_jerk',self.d3,.006)]:
            dy=diff if op is None else op@diff
            j=None
            if linear:j=J if op is None else sp.kron(op,sp.eye(9),format='csr')@J
            add(key,dy*weight,j*weight if linear else None)
        if linear:return costs,sp.vstack(mats,format='csr'),np.concatenate(residuals)
        return costs

