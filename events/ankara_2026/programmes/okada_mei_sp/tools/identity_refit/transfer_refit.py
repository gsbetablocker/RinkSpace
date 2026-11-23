"""Refit the two blades, leg chains and weight transfer on source-reviewed stances."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from scipy.optimize import isotonic_regression

from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry
from calibration.program_tracking.body_tracking.absolute_motion_state import curve_from_packet
from continuity_refit import Refit
from compare import ranges
from source_joint_refit import log, save
from source_review import digest
from world_motion_refit import block_matrix


def dynamic_offset(com, momentum, shots, hz=50):
    """Estimated ground reaction intercept relative to model COM, with angular momentum."""
    offset = np.zeros((len(com), 2))
    valid = np.zeros(len(com), bool)
    for shot in np.unique(shots):
        i = np.flatnonzero(shots == shot)
        sigma = .15 * hz
        acc = gaussian_filter1d(com[i], sigma, order=2, axis=0, mode='nearest') * hz**2
        dh = gaussian_filter1d(momentum[i], sigma, order=1, axis=0, mode='nearest') * hz
        vertical = 9.81 + acc[:, 2]
        offset[i] = (-com[i, 2, None] * acc[:, :2] + np.stack([-dh[:, 1], dh[:, 0]], axis=1)) / np.maximum(vertical[:, None], 4.)
        valid[i] = (vertical > 6.) & (vertical < 18.) & (np.linalg.norm(acc[:, :2], axis=1) < 10.) & (np.linalg.norm(offset[i], axis=1) < .6)
        valid[i[:15]] = False
        valid[i[-15:]] = False
    return offset, valid


class TransferRefit(Refit):
    restrict_to_blade_windows=False

    def __init__(self, parent, prepared, ledger, tracks, programme, review_file, output, warm=None, contours=None, path_marks=None, paths=None):
        self.contact_review = json.loads(review_file.read_text('utf8'))
        self.review_file = review_file
        marks=path_marks or (programme/'fit_v11/crossing_169_1119.json' if contours else None)
        self.follow_exchange=path_marks is not None
        self.direct_centre_gain=3.5 if path_marks else 1.
        self.outline_gain=1.7 if path_marks else 1.
        self.paths=paths
        super().__init__(parent, prepared, ledger, tracks, programme, output, contours, marks)
        assert self.contact_review['source_sha256'] == self.review['source']['sha256']
        self.mass = ContinuousMassGeometry(self.ref)
        self.stance = np.full(len(self.t), -1, int)
        self.on_ice = np.zeros(len(self.t), bool)
        self.air = np.zeros(len(self.t), bool)
        self.load_fraction = np.zeros((len(self.t), 2))
        self.exchange = np.zeros(len(self.t), bool)
        mask = lambda a,b: (self.clock >= a) & (self.clock <= b)
        for row in self.contact_review['support_runs']:
            use = mask(row['first_pts'],row['last_pts'])
            self.stance[use] = row['foot']
            self.load_fraction[use, row['foot']] = 1.
        for a,b in self.contact_review['ground_intervals']:
            self.on_ice |= mask(a,b)
        for row in self.contact_review['flight_interiors']:
            self.air |= mask(row['first_pts'],row['last_pts'])
        for row in self.contact_review['changes']:
            a,b = row['first_pts'],row['last_pts']
            use = mask(a,b)
            u = (self.clock[use]-a)/(b-a)
            # A change window brackets the exchange. Do not prescribe its exact instant.
            self.load_fraction[use,row['new']] = u*u*(3.-2.*u)
            self.load_fraction[use,row['old']] = 1.-u*u*(3.-2.*u)
            self.exchange[use] = True
        protected = self.seed.basis_sparse(self.t[self.air])
        self.fixed = np.union1d(self.fixed,protected.indices)
        self.rotating = np.zeros(len(self.t),bool)
        for a,b in [(28.99,29.26),(47.82,48.36),(49.31,49.70),(77.47,77.78),(80.90,92.64),(116.98,117.37),(124.22,124.83),(126.3,127.18),(131.83,132.55),(138.22,139.40),(152.19,153.12),(156.03,165.56),(171.92,184.84)]:
            self.rotating |= (self.s>=a)&(self.s<=b)
        current=warm or parent
        with np.load(current/'result.npz') as z:
            flat,ok = dynamic_offset(z['com_world_mid'],z['com_specific_angular_momentum_world_m2ps'],z['source_shot_ids'])
            if self.follow_exchange:
                self.exchange_context(z)
        self.offset_balance = np.column_stack([np.interp(self.t,self.ref.times,col) for col in flat.T])
        self.balance_ok = ok[self.frame] & ~self.rotating & ~self.air
        self.balance_ok &= np.isfinite(self.offset_balance).all(1)
        self.source['source_transfer'] = dict(review=str(review_file),sha256=digest(review_file),parent_sha256=digest(parent/'candidate.npz'))
        if warm:
            with np.load(contours) as arcs:
                if str(arcs['warm'])!=digest(warm/'candidate.npz'):
                    prior=json.loads((warm/'source.json').read_text('utf8'))['source_transfer']
                    if 'contours' not in prior and (warm/'source_fit_inputs.json').is_file():
                        prior=json.loads((warm/'source_fit_inputs.json').read_text('utf8'))
                        assert prior['native_parameter_sha256']==digest(warm/'candidate.npz')
                        assert prior['bound_source_sha256']==digest(warm/'source.json')
                    assert prior['contours']==digest(contours)
            self.source['source_transfer'].update(warm=digest(warm/'candidate.npz'),contours=digest(contours),blade_marks=digest(marks))
        if paths:
            path_doc=json.loads(paths.read_text('utf8'))
            assert path_doc['source_sha256']==self.contact_review['source_sha256'] and path_doc['marks_sha256']==digest(marks)
            self.boxes=np.full((len(self.pts),2,2,2),np.nan)
            for row in path_doc['rows']:
                self.boxes[np.searchsorted(self.pts,row['pts']),row['foot']]=row['region']
            self.source['source_transfer']['source_paths_sha256']=digest(paths)
        (output/'source.json').write_text(json.dumps(self.source,ensure_ascii=False,separators=(',',':')),'utf8')

    def source_path_factors(self,frames,uv,drift,add,J):
        if self.paths is None:return
        linear=J is not None
        for f in (0,1):
            k=17+4*f
            selected=np.arange(len(frames))[:,None]*50+np.arange(2*k,2*k+4)
            base=drift[:,k:k+2]
            # Clearly visible previous blade projections anchor depth corrections.
            # In merged silhouettes preserve a wider image corridor with lower weight.
            direct=self.direct[frames,f]
            selected_stance=self.stance[2*frames]==f
            tol=np.where(direct,3.2,np.where(selected_stance,4.8,10.))
            weight=np.where(direct|selected_stance,55.,14.)
            if hasattr(self,'rim_corridor'):
                weight*=self.rim_corridor[frames,f]
            residual=base-np.clip(base,-tol[:,None,None],tol[:,None,None])
            add('prior_native_blade_corridor_'+str(f),residual*weight[:,None,None],
                J[selected.ravel()].multiply(((residual!=0)*weight[:,None,None]).ravel()[:,None]) if linear else None)
            box=self.boxes[frames,f];good=np.isfinite(box[:,0,0]);ii=np.flatnonzero(good)
            if len(ii):
                pred=uv[ii,k:k+2];delta=pred-np.clip(pred,box[ii,:1],box[ii,1:])
                add('two_direction_source_outline_'+str(f),delta*95.,
                    J[selected[ii].ravel()].multiply((95.*(delta!=0)).ravel()[:,None]) if linear else None)

    def exchange_context(self, result):
        """Infer partial stance near a known handoff from its two source anchors and image motion."""
        xy=self.body[:,15:17]
        size=np.maximum(25.,np.linalg.norm(self.body[:,5:7].mean(1)-self.body[:,11:13].mean(1),axis=1))
        lift=(xy[:,0,1]-xy[:,1,1])/size
        lift=np.interp(self.t,self.ref.times,lift)
        self.free_margin=np.zeros(len(self.t))
        observed=self.use[self.frame,15:17].all(1)
        clear=(self.stance>=0)&((1-2*self.stance)*lift>.32)&observed
        self.free_margin[clear]=.012
        self.context=np.zeros((len(self.t),2))
        for row in self.contact_review['changes']:
            a,b=row['first_pts'],row['last_pts'];ix=np.flatnonzero((self.clock>=a)&(self.clock<=b))
            u=(self.clock[ix]-a)/(b-a);old,new=row['old'],row['new']
            # Relative ankle height is informative only when there is a visible lift.
            obs=np.clip(.5+(1-2*new)*lift[ix],0.,1.)
            w=np.minimum(1.,abs(lift[ix])*2.)*observed[ix]
            values=(u+w*obs)/(1+w);values[[0,-1]]=[0.,1.]
            share=isotonic_regression(values).x
            self.load_fraction[ix,new]=share;self.load_fraction[ix,old]=1-share
            for f,share_f in [(new,share),(old,1-share)]:
                self.context[ix,f]=np.clip((share_f-.50)*2,0.,1.)*.78
        # Interpolate a short same-foot occlusion only between two observed endpoints.
        runs=self.contact_review['support_runs']
        for a,b in zip(runs,runs[1:]):
            u,v=a['last_pts'],b['first_pts'];f=a['foot']
            if f!=b['foot'] or v-u>round(.32*12800):continue
            ix=np.flatnonzero((self.clock>u)&(self.clock<v))
            if len(ix) and self.on_ice[ix].all() and len(set(self.cam.shot_ids[self.frame[ix]]))==1:
                self.context[ix,f]=.55
        self.context[~self.on_ice]=0.
        for f in [0,1]:
            self.context[self.stance==f,f]=1.
            self.context[self.stance==1-f,f]=0.
        # Focus the next update on the actual residual of that physical blade.
        O=result['skate_origin_world_mid'];R=result['skate_R_world_mid'];W=result['skate_witness_world_mid']
        arm=np.einsum('nfji,nfj->nfi',R,W-O)
        velocity=(O[2:]-O[:-2]+np.einsum('nfij,nfj->nfi',R[2:]-R[:-2],arm[1:-1]))*25.
        axis=R[1:-1,:,:2,0];axis=axis/np.maximum(.01,np.linalg.norm(axis,axis=2,keepdims=True))
        speed=np.zeros((len(O),2));speed[1:-1]=abs(axis[:,:,0]*velocity[:,:,1]-axis[:,:,1]*velocity[:,:,0])
        self.slip_gain=np.ones((len(self.t),2))
        for f in [0,1]:
            excess=np.clip((speed[:,f]-.35)*2.,0.,3.)
            self.slip_gain[:,f]+=np.interp(self.t,self.ref.times,gaussian_filter1d(excess,3))

    def motion_reference(self):
        # Preserve the actual predecessor swing and angular phase, especially the fast pivots.
        # Dampen isolated deviations in the free boot during its confirmed recovery only.
        goal=self.original.copy()
        smooth=savgol_filter(goal,19,3,axis=0)
        for row in self.contact_review['support_runs']:
            i=np.where((self.clock>=row['first_pts'])&(self.clock<=row['last_pts']))[0]
            if len(i)<7:continue
            f=1-row['foot']
            columns=[4+f,7+f]+list(range(22+4*f,26+4*f))
            window=np.minimum(1.,np.minimum(np.arange(len(i)),np.arange(len(i))[::-1])/8.)
            goal[np.ix_(i,columns)]+=.45*window[:,None,None]*(smooth[np.ix_(i,columns)]-goal[np.ix_(i,columns)])
        return goal

    def transfer_factors(self,ids,core,xyz,h,low,state,add,mapped):
        linear=mapped is not None
        ix=np.flatnonzero(core)
        clock=ids[ix]
        which=self.stance[clock].copy()
        unknown=which<0
        which[unknown]=np.argmin(h[ix[unknown]],axis=1)
        active=self.on_ice[clock]|(self.stance[clock]>=0)
        def footrows(J,feet,dim=3):
            return J[((2*np.arange(len(feet))+feet)[:,None]*dim+np.arange(dim)).ravel()]
        # Signed distance of the lowest runner/toe-pick point, selected on each trial.
        current=h[ix,which]
        wt=np.where(unknown,6600.,9800.)*active*getattr(self,'contact_strength',1.)
        limit=.002
        res=current-np.clip(current,-limit,limit)
        if linear:
            Jlow=mapped(low[ix],[7,8],ix)
            J=footrows(Jlow,which)[2::3].multiply((wt*(res!=0))[:,None])
        add('reviewed_ice_height',wt*res,J if linear else None)
        if self.follow_exchange:
            for foot in (0,1):
                # Finite confidence in an inferred contact never equates the loads of two blades.
                weight=4600.*self.context[clock,foot]*(self.stance[clock]<0)
                above=h[ix,foot]-np.clip(h[ix,foot],-.004,.004)
                deficit=np.minimum(0.,h[ix,foot]-self.free_margin[clock])
                raised=(self.free_margin[clock]>0)&(self.stance[clock]==1-foot)
                J=Jlow[3*(2*np.arange(len(ix))+foot)+2] if linear else None
                add('bracketed_contact_'+str(foot),weight*above,J.multiply((weight*(above!=0))[:,None]) if linear else None)
                add('visible_free_clearance_'+str(foot),3000.*raised*deficit,J.multiply((3000.*raised*(deficit<0))[:,None]) if linear else None)
        # Evaluate velocity of the same point on the rigid blade on both sides of the
        # exposure. Differencing a moving minimum confounds rocking with blade slip.
        if self.follow_exchange:
            inferred=unknown&(self.context[clock].max(1)>.015)
            which[inferred]=self.context[clock[inferred]].argmax(1)
        else:inferred=np.zeros_like(unknown)
        ok=((self.stance[clock]>=0)|inferred)&~self.rotating[clock]&(ix>0)&(ix+1<len(ids))
        valid=np.flatnonzero(ok)
        if len(valid):
            j=ix[valid];f=which[valid];z=ids[j];n=np.arange(len(j))
            same=(self.stance[z-1]==f)&(self.stance[z+1]==f)
            if self.follow_exchange:
                same=self.cam.shot_ids[self.frame[z-1]]==self.cam.shot_ids[self.frame[z+1]]
            j,f,z=j[same],f[same],z[same]
            if len(z):
                n=np.arange(len(j));local=np.einsum('nfji,nfj->nfi',state['R'][j],low[j]-state['O'][j])
                left=state['O'][j-1]+np.einsum('nfij,nfj->nfi',state['R'][j-1],local)
                right=state['O'][j+1]+np.einsum('nfij,nfj->nfi',state['R'][j+1],local)
                vel=(right[n,f]-left[n,f])*50.
                rear=xyz[j,22+4*f];front=xyz[j,23+4*f]
                axis=front[:,:2]-rear[:,:2];length=np.maximum(.04,np.linalg.norm(axis,axis=1))
                direction=axis/length[:,None];side=np.c_[-direction[:,1],direction[:,0],np.zeros(len(j))]
                slip=np.sum(vel*side,axis=1);res=slip-np.clip(slip,-.10,.10)
                if linear:
                    Jvel=(footrows(mapped(right,[7,8],j+1),f)-footrows(mapped(left,[7,8],j-1),f))*50.
                    ends=xyz[j,22:].reshape(len(j),2,4,3)
                    Ja=footrows(mapped(ends[:,:,1],[7,8],j),f)-footrows(mapped(ends[:,:,0],[7,8],j),f)
                    deriva=-side*(np.sum(vel[:,:2]*direction,axis=1)/length)[:,None]
                    J=block_matrix(side[:,None,:])@Jvel+block_matrix(deriva[:,None,:])@Ja
                strength=235. if self.contours is not None else 130.
                if self.follow_exchange:strength=250.*self.slip_gain[z,f]*self.context[z,f]
                add('support_transverse_velocity',strength*res,J.multiply((strength*(res!=0))[:,None]) if linear else None)
        if self.contours is not None:
            # The branch through the foreshortened blade was established from the
            # surrounding source views. Keep the signed heading while allowing translation.
            j=ix[(self.s[clock]>=75.98)&(self.s[clock]<=76.76)]
            if len(j):
                axis=xyz[j,27,:2]-xyz[j,26,:2]
                orig=self.original[ids[j],27,:2]-self.original[ids[j],26,:2]
                angle=np.arctan2(axis[:,1],axis[:,0])-np.arctan2(orig[:,1],orig[:,0])
                angle=np.arctan2(np.sin(angle),np.cos(angle))
                res=angle-np.clip(angle,-.045,.045)
                if linear:
                    direction=np.c_[-axis[:,1],axis[:,0],np.zeros(len(j))]/np.maximum(.001,(axis*axis).sum(1))[:,None]
                    J=block_matrix(direction[:,None])@(mapped(xyz[j,27,None],[8],j)-mapped(xyz[j,26,None],[8],j))
                add('crossing_bearing',2500.*res,J.multiply((2500.*(res!=0))[:,None]) if linear else None)
        # The reaction line changes with centripetal acceleration and angular momentum.
        # A finite band and a wider transfer corridor tolerate uncertain loading time.
        use=self.balance_ok[clock]&((self.stance[clock]>=0)|self.exchange[clock])
        if use.any():
            j=ix[use];z=ids[j];frac=self.load_fraction[z]
            centres=state['pos'][j][:,self.mass.ids]+np.einsum('nsij,sj->nsi',state['axes'][j][:,self.mass.ids],self.mass.offsets[:self.mass.count])
            boot=state['O'][j]+np.einsum('nfij,fj->nfi',state['R'][j],self.mass.offsets[self.mass.count:])
            centres=np.concatenate([centres,boot],axis=1)
            com=self.mass.com(centres)
            target=(low[j]*frac[:,:,None]).sum(1)
            rel=com[:,:2]+self.offset_balance[z]-target[:,:2]
            # Allow fore/aft movement along the supporting blade and natural leaning.
            width=np.where(self.exchange[z],.16,.11)+.18*np.linalg.norm(low[j,0,:2]-low[j,1,:2],axis=1)*self.exchange[z]
            length=np.linalg.norm(rel,axis=1)
            excess=np.maximum(0.,length-width)
            if linear:
                Jmass=mapped(centres,list(self.mass.ids)+[7,8],j)
                W=sp.kron(sp.eye(len(j)),sp.kron(self.mass.mass[None],sp.eye(3)),format='csr')
                Jrel=W@Jmass-block_matrix(np.concatenate([frac[:,k,None,None]*np.eye(3) for k in range(2)],axis=2))@mapped(low[j],[7,8],j)
                n=np.c_[rel/np.maximum(.001,length)[:,None],np.zeros(len(j))]
                J=(block_matrix(n[:,None])@Jrel).multiply((390.*(excess>0))[:,None])
            add('reaction_line_support_corridor',390.*excess,J if linear else None)

    def checkpoint(self,c):
        changed=np.any(c.position_controls!=self.seed.position_controls,axis=1)|np.any(c.rotation_controls!=self.seed.rotation_controls,axis=(1,2,3))
        B=c.basis_sparse(self.ref.times)[:,changed];B.eliminate_zeros()
        ranges_pts=[[q['first_pts'],q['last_pts']] for q in ranges(B.getnnz(axis=1)>0,self.pts)]
        save(self.out,'candidate.npz',self.packet,c,self.ref,dict(stage='source_weight_transfer',parent_sha256=digest(self.parent/'candidate.npz'),review_sha256=digest(self.review_file),changed_ranges_pts=ranges_pts,physics_hz=100))


def run(parent,prepared,ledger,tracks,programme,review,output,warm=None,contours=None,path_marks=None,paths=None):
    output.mkdir(exist_ok=True,parents=True)
    log(output,'start',parent=str(parent),review=str(review))
    if bool(warm)!=bool(contours):raise ValueError('Warm state and source contours must be supplied together')
    model=TransferRefit(parent,prepared,ledger,tracks,programme,review,output,warm,contours,path_marks,paths)
    log(output,'ready',support_intervals=len(model.contact_review['support_runs']),transfers=len(model.contact_review['changes']))
    initial=model.seed
    if warm:
        with np.load(warm/'candidate.npz') as z:initial=curve_from_packet(z)
    result=model.fit(initial,[-1,0,1,2,4,5,7,8],'support_and_free_leg')
    model.checkpoint(result)
    log(output,'complete',path=str(output/'candidate.npz'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('parent','prepared','ledger','tracks','programme','review','output'):
        parser.add_argument(field,type=lambda p:Path(p).resolve())
    for field in ('warm','contours','path_marks','paths'):
        parser.add_argument('--'+field,type=lambda p:Path(p).resolve())
    run(**vars(parser.parse_args()))

