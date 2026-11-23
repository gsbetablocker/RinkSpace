"""Fit the registered articulated programme, including image, contact, grasp and free flight.

Use --mode blind for protected native exposures, or --mode delivery to reconstruct
all source observations with the same objective. Neither path selects individual
exposures for different loss weights.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse,json,time,sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F
from joint_evidence import WORK,BASE,PREVIOUS,PROGRAM,OBS,digest,protocol,partition,write
from joint_identity import resolve
from fit_transitions import prepared,bind
from joint_source_objective import Objective,LANDMARK,tensor as T,index as I,basis,quat,qexp,qlog,qmul,conj,matrix
from source_joint_refit import save,POLICY
from opening_support import samples
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve,_exp,greville_times
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference,curve_from_packet
from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry
from calibration.program_tracking.body_tracking.programme_joint_limits import authored_bases,JOINTS,NAMES
from motion_overlay import moving_projection
from calibration.program_tracking.body_tracking.skate_physics import fk_state

def log(stage,**kwargs):
    entry=dict(stage=stage,**kwargs)
    with (WORK/'fit.jsonl').open('a',encoding='utf8') as file:file.write(json.dumps(entry,allow_nan=False)+'\n')
    print(stage,kwargs,flush=True)

def mv(r,x):return (r@x[...,None]).squeeze(-1)
def robust(x,s):return 2*s*s*(torch.sqrt(1+(x/s).square())-1)
def mean_where(v,w):return (v*w).sum()/w.expand_as(v).sum().clamp_min(1)
def array(t):return t.detach().cpu().numpy()
def contiguous(mask):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return zip(edges[::2],edges[1::2])
def strip(values,mask):
    """Remove pose-dependent image corrections/attachments from missing observations."""
    x=values.copy()
    for a,b in contiguous(mask):
        w=np.linspace(0,1,b-a+2)[1:-1].reshape((-1,)+(1,)*(x.ndim-1))
        x[a:b]=(1-w)*x[a-1]+w*x[b]
    return x

def blind_curve(curve,clock,regions):
    knots=curve.knots;time=greville_times(knots)+clock
    P=curve.position_controls.copy();R=curve.rotation_controls.copy();chart=curve.edge_reference_quaternion.copy()
    for a,b in regions:
        # Remove every control whose support intersects the guard, including camera readout.
        mask=(knots[:-4]+clock<=b+.115)&(knots[4:]+clock>=a-.115)
        k=np.flatnonzero(mask);lo=k[0]-1;hi=k[-1]+1
        u=(time[k]-time[lo])/(time[hi]-time[lo]);duration=time[hi]-time[lo]
        v0=(P[lo]-P[lo-2])/(time[lo]-time[lo-2]);v1=(P[hi+2]-P[hi])/(time[hi+2]-time[hi])
        w=u[:,None];P[k]=(2*w**3-3*w*w+1)*P[lo]+(-2*w**3+3*w*w)*P[hi]+duration*((w**3-2*w*w+w)*v0+(w**3-w*w)*v1)
        omega=Rotation.from_matrix(R[lo-2].transpose(0,2,1)@R[lo]).as_rotvec()/(time[lo]-time[lo-2])
        end=R[lo]@_exp(omega*duration)
        residual=Rotation.from_matrix(end.transpose(0,2,1)@R[hi]).as_rotvec()
        R[k]=R[lo]@_exp(omega[None]*duration*u[:,None,None])@_exp(residual[None]*(u*u*(3-2*u))[:,None,None])
        rel=R[lo:hi].transpose(0,1,3,2)@R[lo+1:hi+1];q=quat(rel)
        chart[lo:hi]=q*np.where(q[...,-1:]<0,-1,1)
    return AbsoluteMotionCurve(knots,P,R,chart)

def posterior(cost,change,cuts):
    """Forward-backward in probability space, normalized at every exposure."""
    n,k=cost.shape
    likelihood=np.exp(-np.clip(cost-cost.min(1,keepdims=True),0,40))
    eye=np.eye(k);trans=eye[None]*(1-change[:,None,None])+(1-eye)[None]*change[:,None,None]/(k-1)
    trans[cuts]=1/k
    alpha=np.empty_like(likelihood);q=np.full(k,1/k)
    for i in range(n):
        v=(q@trans[i])*likelihood[i];q=alpha[i]=v/v.sum()
    q=np.ones(k);out=np.empty_like(alpha)
    for i in range(n-1,-1,-1):
        v=alpha[i]*q;out[i]=v/v.sum();q=trans[i]@(q*likelihood[i]);q/=q.sum()
    return out

class JointFit:
    proj=Objective.proj
    structure_loss=Objective.structure_loss
    def __init__(self,mode,initial=False):
        self.mode=mode;self.seed=WORK/(mode+'_seed');self.out=self.seed if initial else WORK/mode;self.out.mkdir(exist_ok=True)
        self.refine=not initial
        self.ref,self.cam,_,self.doc,self.packet=bind(prepared,BASE/'source.json',BASE/'candidate.npz')
        ref=self.ref;self.pts=ref.p['pts'];self.t=self.pts/12800;self.n=len(self.t)
        cfg=protocol();self.held,guard=partition(self.t,cfg);self.hidden=guard if mode=='blind' else np.zeros(self.n,bool)
        self.train=~self.hidden
        # Reset every pre-existing body control influenced by a hidden exposure. An observed
        # exposure in the reconstruction may use its registered native source initializer.
        if self.refine:
            with np.load(self.seed/'candidate.npz') as seed:self.curve=curve_from_packet(seed)
        else:self.curve=blind_curve(ref.absolute_curve,self.t[0],cfg['test_s']) if self.hidden.any() else ref.absolute_curve
        self.ref=absolute_reference(ref,self.curve);ref=self.ref
        ratios=np.load(PREVIOUS/'paired_source_height.npy')
        _,shape_guard=partition(self.t,cfg)
        shape_m=np.median(ratios[~shape_guard[ratios[:,0].astype(int)],2])
        bp=ref.binding.packet();v=bp['upper'][np.unique(bp['collar'])];rise=(v[:,2]-np.interp(v[:,0],bp['xs'],bp['floor'])).mean()
        self.height=float(ref.binding.fixed_upper_height_log+np.log1p(shape_m/(rise*ref.binding.ratio)))
        ref.binding.fixed_upper_height_log=self.height
        self.idx,self.b=basis(self.curve,ref.times);self.beta=self.b.flip(-1).cumsum(-1).flip(-1)[:,1:]
        self.mid_idx,self.mid_b=basis(self.curve,(ref.times[:-1]+ref.times[1:])*.5)
        self.mid_beta=self.mid_b.flip(-1).cumsum(-1).flip(-1)[:,1:]
        if self.refine:
            self.subbasis=[]
            for fraction in [.25,.75]:
                tt=(1-fraction)*ref.times[:-1]+fraction*ref.times[1:]
                ix,bb=basis(self.curve,tt);self.subbasis.append((ix,bb,bb.flip(-1).cumsum(-1).flip(-1)[:,1:]))
        self.q=T(quat(self.curve.rotation_controls));self.p=T(self.curve.position_controls);self.chart=T(self.curve.edge_reference_quaternion)
        self.delta=torch.nn.Parameter(torch.zeros((len(self.p),23,3),device='cuda'))
        self.mask=np.ones((len(self.p),23,1),'f4')
        fixed=np.unique(self.curve.basis_sparse(samples(ref,POLICY)).indices)
        self.mask[np.ix_(fixed,[0,1,2,3,5,6,8,9])]=0
        self.mask=T(self.mask)
        self.parents=ref.body.parents[:22];self.bone=T((ref.body.J[:22]-ref.body.J[self.parents])*ref.body.scale)
        self.levels=[];depth=np.zeros(22,int)
        for j in range(1,22):depth[j]=depth[self.parents[j]]+1
        order=np.argsort(depth,kind='stable');self.reorder=I(np.argsort(order))
        for lev in range(1,depth.max()+1):
            ch=order[depth[order]==lev];par=order[depth[order]==lev-1]
            self.levels.append((I(ch),I([np.where(par==self.parents[j])[0][0] for j in ch])))
        self.mapping=I(LANDMARK);self.ratio=ref.binding.ratio;self.camera=T(self.cam.midpoint['values'])
        with np.load(BASE/'result.npz') as z:
            self.shots=z['source_shot_ids'];axes=z['native_body_FK_world_R_mid'];joints=z['native22_world_mid']
            att=np.einsum('nkji,nkj->nki',axes[:,LANDMARK],(z['COCO_world_mid']-joints[:,LANDMARK])/self.ratio)
            self.attach=T(strip(att,guard))
            palm=np.einsum('nji,nj->ni',axes[:,20],(z['grasp_palm_world_mid']-joints[:,20])/self.ratio)
            self.palm=T(strip(palm,guard))
            self.segment=T(json.loads(str(z['grasp_geometry_json']))['segment_local_solver'])
            prior_uv=z['COCO_uv'];self.shot_cut=np.r_[True,self.shots[1:]!=self.shots[:-1]]
        self.mass=ContinuousMassGeometry(ref);self.frac=T(self.mass.mass);self.offset=T(self.mass.offsets);self.inertia=T(self.mass.inertia)
        self.structure=(I(JOINTS),T(quat(authored_bases(ref.body.J))))
        cfg=json.loads(open(ref.source_document['programme_structure']['policy'],encoding='utf8').read())['envelopes'];self.ranges=[]
        for name in NAMES:
            entry=cfg[name.split('_')[-1]]
            self.ranges.append(tuple(T(np.deg2rad(entry[k])) for k in ['flex_degrees','flex_grid_degrees','swing_axes_degrees','scale_degrees']))
        z=np.load(BASE/'trajectory.npz');self.bind_R=T(z['attachment_R']);self.ank=T(z['ankle_in_shoe'])
        self.relative=T(self.ref.at(self.ref.times)['skate_relative_R'])
        bp=ref.binding.packet();lower=bp['template']['vertices'];upper=bp['upper'];collar=np.unique(bp['collar'])
        geo=json.loads(str(z['contact_geometry_json']));cloud=np.vstack([g['points'] for g in geo['contact_point_groups'] if g['semantic'] in ('runner','toe_pick')])
        self.floor=T(cloud[ConvexHull(cloud).vertices]);surface=np.vstack([lower,upper]);hull=ConvexHull(surface).vertices
        # Retain extreme points over a fixed dense set of directions including broadside views.
        dirs=np.random.default_rng(194).normal(size=(3,132));select=np.unique(hull[(surface[hull]@dirs).argmax(0)])
        ring=upper[collar];runner=z['edges_local'][:,::5].mean(0)
        self.material=T(np.vstack([ring,runner,surface[select]]))
        self.ring=slice(0,len(ring));self.edge=slice(len(ring),len(ring)+len(runner));self.surface=slice(self.edge.stop,None)
        self.sole_ends=T([[0.,0.,bp['floor'][0]],[bp['xs'][-1],0.,bp['floor'][-1]]])
        self.source_data()
        self.calibrate(prior_uv)
        self.contact=T(np.full((self.n,4),.25));self.identity=T(np.tile([.98,.02],(self.n,1)))

    def source_data(self):
        z=np.load(OBS/'body_track_source.npz');np.testing.assert_array_equal(z['pts'],self.pts)
        order=np.argsort(z['model_joint_ids'],axis=1);y=np.take_along_axis(z['uv'],order[:,:,None],axis=1)
        ok=np.take_along_axis(z['use'],order,axis=1)&np.isfinite(y).all(-1)&self.train[:,None]
        self.target=T(np.where(ok[...,None],y,0));self.use=T(ok)
        sh=np.load(OBS/'shoe_occlusion_source.npz');assert np.array_equal(sh['source_pts'],self.pts)
        normal=np.stack([np.cos(np.arange(16)*np.pi/8),np.sin(np.arange(16)*np.pi/8)],1)
        self.dirs=T(normal);poly=np.nan_to_num(sh['region']);proj=poly@normal.T
        valid=sh['boundary_valid']&sh['visible'][:,:,None]&(sh['role']==1)[:,:,None]&self.train[:,None,None]
        self.source_identity=resolve(y,ok,sh['region'],valid,self.shots,self.train)
        # The contour track carries its own source-foot assignment. The cuff was sampled
        # from detector shins and follows the leg track instead.
        overlap=np.where(self.train,sh['source_pair_overlap'],1.);material_swap=np.clip(.001+.33*np.maximum(0,overlap-.10),.001,.30)
        self.material_identity=T(np.stack([1-material_swap,material_swap],1))
        best=np.where(valid[...,None],proj,-1e6).max(2);use=best>=proj.max(2)-2
        self.outline=T(np.where(use,best,0));self.ouse=T(use)
        self.partial=T(sh['partial_boundary']|(sh['source_pair_overlap'][:,None]>.12))
        self.ambiguity=(sh['source_pair_overlap']>.12)|(~ok[:,15:17].all(1))|(np.linalg.norm(y[:,15]-y[:,16],axis=-1)<28)
        c=np.load(PROGRAM/'flip_feet_1121/rgb_cuffs.npz')
        self.cuff=T(np.nan_to_num(c['uv']));self.cw=T((c['score']>14)*self.train[:,None])
        st=np.load(WORK/'source_steel.npz');points=st['uv'];normal=st['normal']
        # Include directly read material rows. All observations share one uncertainty model.
        manual={}
        for f in ['source_check.json','frozen_check.json']:
            for t,side,x,yv in json.loads((PREVIOUS/f).read_text('utf8'))['rows']:
                manual[round(t*12800),side]=np.column_stack([x,yv])
        from pathlib import Path
        sys.path.insert(0,str(PREVIOUS))
        from observe import traces
        for t,v in traces.items():manual[round(t*12800),1]=np.asarray(v)
        ptsbig=np.full((self.n,2,9,2),np.nan,'f4');ptsbig[:,:,:7]=points;quality=np.ones((self.n,2))
        for (stamp,f),rows in manual.items():
            i=np.searchsorted(self.pts,stamp);ptsbig[i,f]=np.nan;ptsbig[i,f,:len(rows)]=rows
            normal[i,f]=[0,1];quality[i,f]=2.
        has=np.isfinite(ptsbig).all(-1)&self.train[:,None,None]
        self.line=T(np.nan_to_num(ptsbig));self.line_use=T(has*quality[...,None]);self.line_norm=T(normal)
        self.support=np.zeros((self.n,2));self.off=np.zeros_like(self.support);self.flight=np.zeros(self.n)
        self.unsure=np.zeros(self.n,bool);self.grip=np.zeros_like(self.support)
        for ep in self.doc['source_episode_review']['episodes']:
            mask=(self.pts>=ep['start_pts'])&(self.pts<=ep['end_pts_inclusive'])&self.train
            k=ep['kind'];foot=ep['foot']
            if k=='support_candidate':self.support[mask,foot]=1
            elif k=='free_foot_off_ice_candidate':self.off[mask,foot]=1
            elif k=='flight_visible_candidate':self.flight[mask]=1
            elif k=='hand_to_raised_shoe_grasp_candidate':self.grip[mask,foot]=1
            elif k in ['contact_transition_uncertain','possible_flight_unresolved','possible_point_contact','transition_unknown']:self.unsure|=mask
        rev=np.load(PROGRAM/'body_transfer_1119/review_arrays.npz')
        self.ordinary=(rev['kind'][:,None]=='reviewed_stance')&(rev['foot'][:,None]==np.arange(2))&self.train[:,None]
        self.support=np.maximum(self.support,self.ordinary*.80)
        self.support[self.unsure]=0;self.off[self.unsure]=0;self.flight[self.unsure]=0
        self.grip=T(self.grip);self.bits=T([[0,0],[1,0],[0,1],[1,1]])
        self.fg=np.load(OBS/'person_foreground.npz');self.fgbox=T(self.fg['bounds']);self.fgactive=T(self.fg['active']&self.train)
        self.field=T(self.fg['distance'].astype('f4'))[:,None]
        mesh=self.ref.binding.surface
        verts=mesh.compact_vertex_ids;weights=mesh.weights[verts];labels=weights.argmax(1);labels=np.where(labels>=22,np.where(labels<40,20,21),labels)
        # Visible articulated envelope uses sparse true surface vertices. Final reprojection uses the full mesh.
        self.surf_joint=I(labels);self.surf_ids=verts
        self.grip_ordinary=T(self.ordinary&~self.unsure[:,None])
        self.positive=T(self.support)
        n=self.n;ep=np.full((n,2,2,2),np.nan);sole=ep.copy()
        evidence=json.loads((PROGRAM/'body_pose_1120/verified/pose_evidence.json').read_text('utf8'))
        for row in evidence['heel_to_toe']:
            if row['role']=='fit':ep[np.searchsorted(self.pts,row['pts']),row['foot']]=row['uv']
        for row in self.doc['whole_skate_source']['directed_boot_rows']:
            if row['role']=='fit':sole[np.searchsorted(self.pts,row['pts']),row['foot']]=[row['heel_uv'],row['toe_uv']]
        self.end_targets=[];self.end_use=[]
        for target in [ep,sole]:
            self.end_targets.append(T(np.nan_to_num(target)));self.end_use.append(T(np.isfinite(target[...,0])&self.train[:,None,None]))
        if self.refine:
            with np.load(WORK/('source_mesh_arcs_'+self.mode+'.npz')) as m:
                assert str(m['seed_sha256'])==digest(self.seed/'candidate.npz')
                self.arc_local=T(m['local']);self.arc_native=T(m['uv']);self.arc_target=T(np.nan_to_num(m['source']))
                self.arc_normal=T(np.nan_to_num(m['normal']));self.arc_ok=T(m['visible']&self.train[:,None,None])
        self.obs_count=dict(body=int(ok.sum()),outline=int(use.sum()),steel=int(has.sum()),guard=int(self.hidden.sum()))

    def calibrate(self,prior_uv):
        # Construct row corrections from this seed, including the reinitialised blind gap.
        ref=self.ref;out=[]
        mat=array(self.material);verts=self.surf_ids;labels=array(self.surf_joint)
        body_surface=ref.binding.surface
        for a in range(0,self.n,32):
            ii=np.arange(a,min(a+32,self.n));ts=ref.times[ii,None]+self.cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)
            st=ref.at(ts.ravel());fk=fk_state(ref,st,np.zeros((ts.size,69)))
            body=ref.world(st)['coco'];shoe=fk['O'][:,:,None]+np.einsum('nfij,vj->nfvi',fk['R'],mat)
            uv=moving_projection(self.cam,np.concatenate([body,shoe.reshape(len(body),-1,3)],1).reshape(len(ii),5,-1,3),ii)['uv'];out.append(uv)
            # Use shaped rest offsets for a conservative outside-foreground penalty; no per-frame fitted target.
        rest=(body_surface.shaped[verts]-ref.body.J[labels])*ref.body.scale
        self.surf_att=T(rest)
        obs=np.concatenate(out);self.image_correction=0;self.shoe_corr=0
        self.image_correction=T(np.zeros_like(obs[:,:17]));self.shoe_corr=T(np.zeros((self.n,2,len(mat),2)))
        chunks=[];shoes=[]
        with torch.no_grad():
            for a in range(0,self.n,512):
                sl=slice(a,min(a+512,self.n));s=self.state(sl);chunks.append(array(s['uv']));shoes.append(array(s['shoe']))
        self.image_correction=T(obs[:,:17]-np.concatenate(chunks))
        self.shoe_corr=T(obs[:,17:].reshape(self.n,2,len(mat),2)-np.concatenate(shoes))
        if self.refine:
            with torch.no_grad():
                baseline=[]
                for a in range(0,self.n,512):
                    sl=slice(a,min(a+512,self.n));s=self.state(sl)
                    points=s['org'][:,:,None]+mv(s['rr'][:,:,None],self.arc_local[sl])
                    baseline.append(self.proj(points.flatten(1,2),sl).reshape(*points.shape[:-1],2))
                self.arc_corr=self.arc_native-torch.cat(baseline)
        log('source_blocks',mode=self.mode,**self.obs_count)

    def pose(self,ix,weights,beta):
        d=self.delta[ix]*self.mask[ix];P=((self.p[ix]+d[:,:,0]*.15)*weights[:,:,None]).sum(1)
        q=qmul(self.q[ix],qexp(d[:,:,1:]));edge=qmul(conj(q[:,:-1]),q[:,1:])
        edge=edge*torch.where((edge*self.chart[ix[:,:3]]).sum(-1,keepdim=True)>=0,1.,-1.)
        ex=qexp(qlog(edge)*beta[:,:,None,None]);localq=qmul(qmul(qmul(q[:,0],ex[:,0]),ex[:,1]),ex[:,2]);local=matrix(localq)
        pos=[P[:,None]];rot=[local[:,:1]]
        for ch,par in self.levels:
            r=rot[-1][:,par];pos.append(pos[-1][:,par]+mv(r,self.bone[ch]));rot.append(r@local[:,ch])
        return torch.cat(pos,1)[:,self.reorder],torch.cat(rot,1)[:,self.reorder],localq,local

    def state(self,sl):
        J,R,localq,local=self.pose(self.idx[sl],self.b[sl],self.beta[sl])
        body=J[:,self.mapping]+mv(R[:,self.mapping],self.attach[sl])
        uv=self.proj(body,sl)+self.image_correction[sl]
        rr=R[:,[7,8]]@self.bind_R@self.relative[sl];org=J[:,[7,8]]-mv(rr,self.ank)
        mat=org[:,:,None]+mv(rr[:,:,None],self.material)
        shoe=self.proj(mat.flatten(1,2),sl).reshape(*mat.shape[:-1],2)+self.shoe_corr[sl]
        heights=org[:,:,2:3]+(rr[:,:,2,:]@self.floor.T);low,id0=heights.min(-1)
        w=J*self.ratio+mv(R,self.offset[:22]);ws=org*self.ratio+mv(rr,self.offset[22:])
        centers=torch.cat([w,ws],1);globalr=torch.cat([R,rr],1)
        return dict(uv=uv,shoe=shoe,J=J,R=R,org=org,rr=rr,low=low*self.ratio,low_id=id0,centers=centers,rot=globalr,
                    com=(centers*self.frac[None,:,None]).sum(1),localq=localq,local=local)

    def phase_update(self):
        low=[];uv=[];com=[]
        with torch.no_grad():
            for a in range(0,self.n,512):
                s=self.state(slice(a,min(a+512,self.n)));low.extend(array(s['low']));uv.extend(array(s['uv'])[:,13:17]);com.extend(array(s['com']))
        low=np.array(low);com=np.array(com);vel=np.zeros_like(low);acc=np.zeros_like(com)
        for shot in np.unique(self.shots):
            ix=self.shots==shot;vel[ix]=np.gradient(low[ix],.02,axis=0)
            acc[ix]=np.gradient(np.gradient(gaussian_filter1d(com[ix],1.2,axis=0),.02,axis=0),.02,axis=0)
        # Geometry is weak evidence in a transition because its depth is inferred. Source evidence remains distinct.
        foot_cost=np.minimum(4,(np.abs(low)/.055)**1.4)+.30*np.minimum(abs(vel)/1.2,3)
        airborne_cost=.32*np.maximum(0,1-np.abs(low)/.04)
        geom=np.where(self.unsure[:,None],.15,.65)
        c=[]
        for state in [[0,0],[1,0],[0,1],[1,1]]:
            on=np.asarray(state)
            cost=(geom*(foot_cost*on+airborne_cost*(1-on))+self.support*(1-on)*4.8+self.off*on*4).sum(1)
            if np.any(on):cost+=self.flight*6
            else:cost+=np.minimum(2.3,np.linalg.norm(acc-[0,0,-9.81],axis=-1)/7)*np.where(self.unsure,.10,.55)
            c.append(cost)
        change=np.where(self.unsure,.38,.13);cp=posterior(np.stack(c,1),change,self.shot_cut)
        # Retain alternative contact histories, particularly when the two sources disagree.
        cp[self.unsure]=.74*cp[self.unsure]+.26*.25
        self.contact=T(cp)
        actual=array(self.target)[:,13:17].reshape(self.n,2,2,2);use=array(self.use)[:,13:17].reshape(self.n,2,2)
        pred=np.array(uv).reshape(self.n,2,2,2)
        ec=[]
        for f,valid in [(actual,use),(actual[:,:,::-1],use[:,:,::-1])]:
            dist=np.linalg.norm(pred-f,axis=-1);ec.append((np.minimum(dist,60)*valid).sum((1,2))/np.maximum(valid.sum((1,2)),1)/12)
        ec=.38*np.stack(ec,1)-np.log(np.maximum(self.source_identity,1e-8))
        ec[self.hidden]=0
        h=posterior(ec,np.where(self.ambiguity,.26,.18),self.shot_cut);self.identity=T(h)
        return cp,h
    def loss(self,a,b):
        sl=slice(a,b);s=self.state(sl);y=self.target[sl];use=self.use[sl]
        # The source side is shared by its knee, ankle, boot and blade. A crossing is one discrete alternative.
        whole=s['uv'];upper=mean_where(robust(whole[:,:13]-y[:,:13],6).sum(-1),use[:,:13])
        lower=whole[:,13:].reshape(-1,2,2,2);leg=y[:,13:].reshape(-1,2,2,2);lw=use[:,13:].reshape(-1,2,2)
        shoe=s['shoe'];ext=(shoe[:,:,self.surface]@self.dirs.T).amax(2)
        ring=shoe[:,:,self.ring];rc=ring.mean(2);curve=shoe[:,:,self.edge]
        state_i=self.identity[sl]
        legs=0;outline=0;cuff=0;steel=0
        for swap in (0,1):
            ind=[1,0] if swap else [0,1]
            w=state_i[:,swap]
            legs+=((robust(lower-leg[:,:,ind],5).sum(-1)*lw[:,:,ind]).sum((1,2))*w).sum()/lw.sum().clamp_min(1)
            ow=self.ouse[sl][:,ind];od=ext-self.outline[sl][:,ind]
            # On a partly occluded instance only the visible outer arc constrains its envelope.
            od=torch.where(self.partial[sl][:,ind,None]>0,od.clamp_max(0),od)
            mw=self.material_identity[sl,swap]
            outline+=(robust(od,4.)*ow*mw[:,None,None]).sum()/ow.sum().clamp_min(1)
            cw=self.cw[sl][:,ind];point=self.cuff[sl][:,ind];diff=point-rc
            orientation=diff/(diff.norm(dim=-1,keepdim=True)+1e-5)
            reach=((ring-rc[:,:,None])*orientation[:,:,None]).sum(-1).amax(-1)
            cd=(diff.norm(dim=-1)-reach).clamp_min(0)
            cuff+=((robust(cd,4)+.12*robust(diff,6).sum(-1))*cw*w[:,None]).sum()/cw.sum().clamp_min(1)
            v=self.line[sl][:,ind];sw=self.line_use[sl][:,ind];segment=curve[:,:,1:]-curve[:,:,:-1]
            off=v[:,:,:,None]-curve[:,:,None,:-1];dot=(off*segment[:,:,None]).sum(-1)
            t=(dot/segment.square().sum(-1)[:,:,None].clamp_min(.01)).clamp(0,1)
            gap=(off-t[...,None]*segment[:,:,None]).square().sum(-1).amin(-1)
            steel+=((torch.sqrt(1+gap/9)-1)*18*sw*mw[:,None,None]).sum()/sw.sum().clamp_min(1)
        # Source foreground is a union; never pull the rear limb onto the front limb.
        v=s['J'][:,self.surf_joint]+mv(s['R'][:,self.surf_joint],self.surf_att)
        surf=self.proj(v,sl);box=self.fgbox[sl];grid=2*(surf-box[:,None,:2]+.5)/(box[:,None,2:]-box[:,None,:2]).clamp_min(1)-1
        field=F.grid_sample(self.field[sl],grid[:,:,None],align_corners=False,padding_mode='border')[:,0,:,0]
        inside=(grid.abs()<1).all(-1)&(surf[:,:,0]>0)&(surf[:,:,1]>0)&(surf[:,:,0]<1920)&(surf[:,:,1]<1080)
        foreground=mean_where(robust(field,6),inside*self.fgactive[sl,None])
        cp=self.contact[sl];on=cp@self.bits
        entropy=-(cp*cp.clamp_min(1e-9).log()).sum(1)/np.log(4)
        certainty=(1-entropy).square()
        known=self.grip_ordinary[sl]
        marginal=on.clamp(1e-6,1-1e-6)
        foot_cert=1+(marginal*marginal.log()+(1-marginal)*(1-marginal).log())/np.log(2)
        ground_weight=on.square()*foot_cert
        ground=mean_where(robust(s['low']*100,1.2),ground_weight)
        # Unambiguous, source-supported stances also penalize the upper tail; a hard timestamp never enters here.
        confident=ground_weight*self.positive[sl]
        stance_gap=(s['low'].abs()*100-.5).clamp_min(0)
        support_tail=mean_where(stance_gap.square(),confident)
        penetration=(-s['low']*100-.25).clamp_min(0).square().mean()
        gle=(known*.9+on*.1)*on*certainty[:,None]
        same=T((self.shots[a:b-2]==self.shots[a+2:b]))
        rr=s['rr'];org=s['org'];ids=s['low_id'][1:-1];loc=self.floor[ids]
        velocity=(org[2:]-org[:-2]+mv(rr[2:]-rr[:-2],loc))*self.ratio/.04
        heading=rr[1:-1,:,:2,0];norm=heading.norm(dim=-1)
        lateral=(velocity[:,:,:2]*heading.flip(-1)*T([-1,1])).sum(-1)/norm.clamp_min(.1)
        glide=mean_where(robust(lateral,.45),gle[1:-1]*(norm>.40)*same[:,None])
        contact_v=mean_where(robust(velocity[:,:,2],.45),on[1:-1].square()*certainty[1:-1,None]*same[:,None])
        # Centre of mass and complete segment angular momentum around that moving centre.
        cen=s['centers'];rcm=s['com'];acc=(rcm[2:]-2*rcm[1:-1]+rcm[:-2])/.0004
        airtime=cp[:,0].square()*(1-entropy)
        af=airtime[1:-1]*same
        gravity=mean_where(robust(acc-T([0,0,-9.81]),2.8).sum(-1),af)
        rc=s['rot'];rel=rc[2:]@rc[:-2].transpose(-2,-1)
        skew=(rel-rel.transpose(-2,-1))/.08
        omega=skew[..., [2,0,1],[1,2,0]]
        C=cen[1:-1]-rcm[1:-1,None];v=(cen[2:]-cen[:-2])/.04
        angular=(torch.linalg.cross(C,v)*self.frac[None,:,None]+mv(rc[1:-1]@self.inertia@rc[1:-1].transpose(-2,-1),omega)*self.frac[None,:,None]).sum(1)
        angular_change=(angular[1:]-angular[:-1])/.02
        flight_spin=mean_where(robust(angular_change,.8).sum(-1),torch.minimum(af[1:],af[:-1]))
        # For a declared same-hand hold use the actual finite shoe material segment.
        # Other hold episodes only name the boot. Both hands compete for that observation.
        lhand=s['J'][:,20]+mv(s['R'][:,20],self.palm[sl])
        right_att=self.palm[sl]*T([-1,1,1])
        rhand=s['J'][:,21]+mv(s['R'][:,21],right_att)
        hands=torch.stack([lhand,rhand],1);line=org[:,:,None]+mv(rr[:,:,None],self.segment)
        diff=hands[:,None]-line[:,:,:1];ab=line[:,:,1]-line[:,:,0]
        along=((diff*ab[:,:,None]).sum(-1)/ab.square().sum(-1)[:,:,None].clamp_min(1e-8)).clamp(0,1)
        distance=(diff-along[...,None]*ab[:,:,None]).norm(dim=-1)*self.ratio
        gripd=distance.amin(-1)
        fixed=self.grip_left[sl];gripd=torch.stack([torch.where(fixed,distance[:,0,0],gripd[:,0]),gripd[:,1]],1)
        grip=mean_where(robust((gripd*100-2.5).clamp_min(0),4),self.grip[sl])
        # In missing images constrain real joint and rotation changes rather than screen-space interpolants.
        missing=1-(use[:,13:].mean(1)+self.ouse[sl].mean((1,2)))/2
        jd=(s['J'][2:]-2*s['J'][1:-1]+s['J'][:-2])*100
        turn=s['local'][:-1].transpose(-2,-1)@s['local'][1:]
        alpha=(turn[1:]-turn[:-1])*20
        motion=mean_where(robust(jd,1.2).mean((1,2))+robust(alpha,2).mean((1,2,3)),(.4+missing[1:-1])*same)
        anatomy=self.structure_loss(s['localq'])/(b-a)
        # Additional physical samples halfway between source exposures constrain centimetre-scale excursions
        # that could otherwise go undetected on a spline with clustered knots.
        ms=slice(a,b-1);mj,mr,mq,_=self.pose(self.mid_idx[ms],self.mid_b[ms],self.mid_beta[ms])
        mrfoot=mr[:,[7,8]]@self.bind_R@self.relative[ms]
        mo=mj[:,[7,8]]-mv(mrfoot,self.ank)
        mz=(mo[:,:,2]+(mrfoot[:,:,2,:]@self.floor.T).amin(-1))*self.ratio
        mc=mj*self.ratio+mv(mr,self.offset[:22]);msk=mo*self.ratio+mv(mrfoot,self.offset[22:])
        mc=(torch.cat([mc,msk],dim=1)*self.frac[None,:,None]).sum(1)
        valid_interval=T(self.shots[a:b-1]==self.shots[a+1:b])
        midacc=((rcm[1:]+rcm[:-1])*.5-mc)*20000
        subflight=mean_where(robust(midacc-T([0,0,-9.81]),3).sum(-1),torch.minimum(airtime[1:],airtime[:-1])*valid_interval)
        mstate=torch.minimum(ground_weight[1:],ground_weight[:-1])
        subground=mean_where(robust(mz*100,1.1),mstate*valid_interval[:,None])
        subice=mean_where(robust((-mz*100-.20).clamp_min(0),1.),valid_interval[:,None])
        bend=(((s['J'][1:]+s['J'][:-1])*.5-mj)*100).norm(dim=-1)
        # Soft allowance for the genuine curved path of limbs in a rotating jump.
        submotion=mean_where(robust((bend-.35).clamp_min(0),.65).mean(1),valid_interval)
        arc=whole.new_zeros(())
        foot_speed=arc;foot_bend=arc
        if self.refine:
            sub=[]
            for ix,bb,bt in self.subbasis:
                jj,rot,_,_=self.pose(ix[ms],bb[ms],bt[ms])
                sub.append(jj[:,[7,8]]-mv(rot[:,[7,8]]@self.bind_R@self.relative[ms],self.ank))
            path=torch.stack((org[:-1],sub[0],mo,sub[1],org[1:]),1)*self.ratio
            velocity=path.diff(dim=1)*200
            # Soft upper-tail costs, including obscured intervals. A high rate is allowed
            # where image and body rotation justify it, while unsupported excursions are costly.
            sw=valid_interval[:,None,None]*(.65+.7*missing[:-1,None,None])
            fast=(velocity.norm(dim=-1)-12).clamp_min(0)
            accel=(velocity.diff(dim=1).norm(dim=-1)*2-.85).clamp_min(0)
            def upper_tail(v):
                return mean_where(v.square(),sw)+.22*(mean_where(v.pow(4),sw)+1e-6).sqrt()
            foot_speed=upper_tail(fast);foot_bend=upper_tail(accel)
            points=s['org'][:,:,None]+mv(rr[:,:,None],self.arc_local[sl])
            proj=self.proj(points.flatten(1,2),sl).reshape(*points.shape[:-1],2)+self.arc_corr[sl]
            # These correspondences refer to a visible physical-foot surface; downweight uncertain identity.
            arc_error=proj-self.arc_target[sl];aw=self.arc_ok[sl]*self.material_identity[sl,:1,None]
            arc=mean_where(robust((arc_error*self.arc_normal[sl]).sum(-1),3.)+.30*robust(arc_error,5.).sum(-1),aw)
        soles=org[:,:,None]+mv(rr[:,:,None],self.sole_ends)
        sole_uv=self.proj(soles.flatten(1,2),sl).reshape(*soles.shape[:-1],2)+self.shoe_corr[sl][:,:,self.edge][:,:,[0,-1]]
        ends=whole.new_zeros(())
        for pred,target,good in zip([curve[:,:,[0,-1]],sole_uv],self.end_targets,self.end_use):
            ends+=mean_where(robust(pred-target[sl],5.).sum(-1),good[sl])
        return dict(body=upper*1.0,legs=legs*1.65,contour=outline*1.45,steel=steel*1.4,visible_arcs=arc*6.,
                    cuff=cuff*.50,foreground=foreground*.12,ground=ground*2.5,ice=penetration*13,
                    glide=glide*12,vertical_speed=contact_v*2.5,stance_tail=support_tail*5.,gravity=gravity*.65,
                    angular=flight_spin*.70,grasp=grip*1.35,anatomy=anatomy*10,continuity=motion*2.3,material_direction=ends*.16,
                    midflight=subflight*.24,midground=subground*2.5,midice=subice*13,midmotion=submotion*7,
                    subframe_foot_speed=foot_speed*5,subframe_foot_acceleration=foot_bend*5)

    def regularizer(self):
        d=self.delta*self.mask
        return d.square().mean()*95.+d.diff(dim=0).square().mean()*520+d.diff(n=2,dim=0).square().mean()*1020

    def run(self,steps):
        gr=json.loads(str(np.load(BASE/'result.npz')['grasp_relations_json']))['grip_interval']
        self.grip_left=torch.as_tensor((self.pts>=gr['start_pts'])&(self.pts<=gr['end_pts'])&self.train,device='cuda')
        fixed_hash=digest(__file__);log('start',mode=self.mode,solver=fixed_hash,protocol=digest(WORK/'protocol.json'),device=torch.cuda.get_device_name(),frames=self.n,steps=steps)
        opt=torch.optim.Adam([self.delta],lr=.0032);start=time.perf_counter()
        for it in range(steps+1):
            if it%20==0 or it==steps:cp,h=self.phase_update()
            opt.zero_grad();totals={}
            for a in range(0,self.n,768):
                b=min(a+768,self.n)
                # Overlap two exposures so no physics interval is dropped at a numerical block boundary.
                lo=max(0,a-2);factor=(b-a)/self.n
                parts=self.loss(lo,b);value=sum(parts.values())*factor
                if it<steps:value.backward()
                for k,v in parts.items():totals[k]=totals.get(k,0)+float(v.detach())*factor
            prior=self.regularizer()
            if it%20==0 or it==steps:
                log('iteration',mode=self.mode,step=it,loss=sum(totals.values())+float(prior.detach()),
                    terms={k:round(v,4) for k,v in totals.items()},spline_prior=float(prior.detach()),
                    blocks=11,elapsed_s=round(time.perf_counter()-start,1),lr=opt.param_groups[0]['lr'])
            if it<steps:
                prior.backward();torch.nn.utils.clip_grad_norm_([self.delta],35);opt.step()
                if it in (int(steps*.55),int(steps*.81)):
                    for g in opt.param_groups:g['lr']*=.46
        diff=array(self.delta*self.mask)
        model=AbsoluteMotionCurve(self.curve.knots,self.curve.position_controls+diff[:,0]*.15,
            self.curve.rotation_controls@_exp(diff[:,1:]),self.curve.edge_reference_quaternion)
        model.check_continuous_edge_update(self.curve)
        prov=dict(stage='whole_programme_body_skates_and_action',mode=self.mode,solver_sha256=fixed_hash,
                  test_protocol_sha256=digest(WORK/'protocol.json'),source_first_steel_sha256=digest(WORK/'source_steel.npz'),
                  parent_sha256=digest(BASE/'candidate.npz'),state_order=['air','left','right','both'],
                  contact_weight_semantics='relative four-state forward-backward weights, uncalibrated',
                  foot_identity_order=['direct','crossed'],source_counts=self.obs_count)
        self.doc['whole_programme_joint_motion']=prov;write(self.out/'source.json',self.doc)
        save(self.out,'candidate.npz',dict(self.packet,fitted_upper_height_log=np.array(self.height)),model,self.ref,prov)
        with np.load(BASE/'trajectory.npz') as prev:params=dict(prev)
        params.update(position=model.position_controls,rotations=model.rotation_controls[:,[0,1,2,4,5,7,8]],
                      chart=model.edge_reference_quaternion[:,[0,1,2,4,5,7,8]],candidate_sha256=digest(self.out/'candidate.npz'))
        np.savez_compressed(self.out/'trajectory.npz',**params)
        np.savez_compressed(self.out/'modes.npz',pts=self.pts,contact=cp,identity=h,source_leg_identity=self.source_identity,
                            material_identity=array(self.material_identity),uncertain_source=self.unsure,
                            blind_core=self.held,excluded=self.hidden,source_support=self.support,source_flight=self.flight)
        log('checkpoint',mode=self.mode,path=str(self.out/'candidate.npz'),sha=prov['solver_sha256'])
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['blind','delivery'],required=True)
    parser.add_argument('--steps',type=int,default=180)
    parser.add_argument('--initial',action='store_true',help='Build a cold, pixel-driven initial curve before visible-surface association')
    args=parser.parse_args();JointFit(args.mode,args.initial).run(args.steps)

