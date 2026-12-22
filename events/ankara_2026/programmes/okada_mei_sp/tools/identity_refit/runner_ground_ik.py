"""Continuous articulated support. Correct both legs with a common pelvis while preserving source rays."""
import sys,json,shutil
import numpy as np
from scipy.sparse import diags,eye
from scipy.sparse.linalg import splu
from runner_image_review import WORK,ROOT,OBS,PROGRAM,PROJECT,read_json,write,digest
from fit_transitions import prepared,bind
from source_joint_refit import POLICY,save
from joint_programme import log
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve,_exp
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference
from calibration.program_tracking.body_tracking.skate_physics import fk_state,batch_features
from calibration.program_tracking.body_tracking.programme_joint_limits import authored_bases
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
def cross_matrix(v):
    x,y,z=v.T;o=np.zeros(len(v))
    return np.stack([o,-z,y,z,o,-x,-y,x,o],axis=1).reshape(-1,3,3)
def derive_source(parent):
    with np.load(parent/'modes.npz') as z:
        pts=z['pts'];cp=z['contact'];unsure=z['uncertain_source'];excluded=z['excluded'];air=z['source_flight']
    ref=np.load(PROGRAM/'body_transfer_1119/review_arrays.npz')
    assert np.array_equal(ref['pts'],pts);sec=pts/12800
    foot=ref['foot'];kind=ref['kind'];shots=ref['shot']
    strong=np.isin(kind,['reviewed_stance','rotation_sequence','event_strip','recovery_sequence'])
    known=(foot[:,None]==np.arange(2)) & strong[:,None]
    known[(sec>=48.06)&(sec<=48.14)]=[True,False]
    known[(sec>=48.82)&(sec<=48.86)]=[False,True]
    eligible=ref['anyice']&~ref['guard']&~unsure&(air==0)&~excluded
    tl=read_json(PROJECT/'events/ankara_2026/programmes/okada_mei_sp/action_timeline_1119.json')
    for row in tl['phases']:
        if '小跳候选' in row['action'] or '小跳候选' in row['source_observation']:
            eligible[(pts>=row['first_pts'])&(pts<row['stop_pts_exclusive'])]=False
    known[excluded|(air>0)]=False
    with np.load(WORK/'support_branches_named_delivery.npz') as z:
        alt=z['states'];disputed=z['conditioned']
    low=BladeTrajectory(parent/'trajectory.npz')(sec)['lowest_steel_m'][:,:,2]
    # Continuous left/right association when only "one blade down" is justified.
    use=eligible&~known.any(1)
    cost=np.minimum(np.abs(low)*100,15)*.40-np.log(np.maximum(.001,np.c_[cp[:,1]+cp[:,3],cp[:,2]+cp[:,3]]))
    cost-=np.where((foot>=0)[:,None]&(foot[:,None]==np.arange(2)),.8,0.)
    back=np.zeros((len(pts),2),int);selected=np.zeros(len(pts),int);acc=cost[0]
    for i in range(1,len(pts)):
        if not use[i-1] or shots[i]!=shots[i-1]:acc=cost[i];continue
        total=acc[:,None]+np.array([[0,2.1],[2.1,0]])
        back[i]=total.argmin(0);acc=total.min(0)+cost[i]
        if i==len(pts)-1 or not use[i+1] or shots[i]!=shots[i+1]:
            state=int(acc.argmin());j=i
            while j>=0 and use[j] and shots[j]==shots[i]:
                selected[j]=state;state=back[j,state];j-=1
    alone=use & ~np.r_[False,use[:-1]] & ~np.r_[use[1:],False]
    selected[alone]=cost[alone].argmin(1)
    both=(sec<=23.96)&~excluded
    fixed=known.copy();fixed[np.flatnonzero(use),selected[use]]=True
    default=cp.argmax(1)
    default[use]=selected[use]+1
    default[known[:,0]] = np.where(cp[known[:,0],3]>cp[known[:,0],1],3,1)
    default[known[:,1]] = np.where(cp[known[:,1],3]>cp[known[:,1],2],3,2)
    default[both]=3
    return pts,shots,known,use,fixed,both,default,alt,disputed,excluded
def positions(ref,curve,clock):
    arm=absolute_reference(ref,curve);res=[]
    for a in range(0,len(clock),450):
        tt=clock[a:a+450];fk=fk_state(arm,arm.at(tt),np.zeros((len(tt),69)))
        f=batch_features(arm.binding,fk['R'],fk['O'])
        sel=np.isin(f['semantics'],['runner','toe_pick'])
        pts=fk['native_world']*arm.binding.ratio
        res.append((pts[:,0],pts[:,[1,2]],pts[:,[4,5]],pts[:,[7,8]],(fk['Q'][:,None]@fk['frames'])[:,[1,2,4,5]],
                    f['height'][:,:,sel].min(-1)))
    return tuple(np.concatenate(x) for x in zip(*res))
def run(mode='delivery',branch=0):
    branch=int(branch)
    parent=WORK/(mode if mode.startswith('material_') else 'assembly_'+mode)
    if mode=='material_observed':
        parent=WORK/('material_shell'+('_alt'+str(branch) if branch else ''))
    elif mode in ('material_paired','material_shell','material_guided') and branch:
        parent=WORK/(mode+'_alt'+str(branch))
    name=('skating_'+mode[9:] if mode.startswith('material_') else 'mounted_'+mode)+('' if not branch else '_alt'+str(branch))
    dest=WORK/name;dest.mkdir(exist_ok=True)
    ref,cam,_,doc,packet=bind(prepared,parent/'source.json',parent/'candidate.npz')
    pts,shots,known,use,fixed,both,state,alternative,disputed,excluded=derive_source(parent)
    base=ref.absolute_curve;source=pts/12800;origin=source[0];ratio=ref.binding.ratio
    if branch:
        alt=alternative[branch-1];conditional=disputed&~known.any(1)&~both&~excluded
        fixed[conditional]=np.array([[0,0],[1,0],[0,1],[1,1]],bool)[alt[conditional]]
        state[conditional]=alt[conditional]
    # Enforce named contact for chosen takeoff/landing hypotheses as well as ordinary skating.
    jump=disputed&~known.any(1)&~use&~both&~excluded
    fixed[jump]=np.array([[0,0],[1,0],[0,1],[1,1]],bool)[state[jump]]
    if mode in ('material_separated','material_native','material_paired','material_shell','material_observed','material_guided'):
        # A known foot may remain on the ice while the other is merely a plausible
        # second contact. Assign both only if this conditional path actually enforces both.
        dual=known.any(1)&(state==3)&~excluded
        fixed[dual]=True
        if branch==2:
            # Explicitly test the later toe release suggested in the source review.
            # Its geometry and image residuals are measured independently of this choice.
            for a,b,s in [(48.16,48.18,2),(48.20,48.22,0),(48.74,48.78,0),(48.80,48.82,2)]:
                sel=(source>=a)&(source<=b)&~excluded
                state[sel]=s;fixed[sel]=np.array([[0,0],[1,0],[0,1],[1,1]],bool)[s]
    fixed[both|excluded]=False
    glide={}
    if mode.startswith('material_'):
        from runner_glide_constraint import solve_glides
        image=None
        if mode in ('material_observed','material_guided'):
            with np.load(ROOT/'original_boot_envelopes.npz') as sh:
                image=sh['weight'].max(2)*2.3
            with np.load(ROOT/'paired_native_edges.npz') as steel:
                np.maximum.at(image,(steel['ix'],steel['foot']),np.clip(steel['weight']*4,0,5))
        base,glide=solve_glides(ref,cam,base,source,shots,fixed,excluded,image_support=image)
    k=np.arange((len(pts)-1)*8+1);i=k//8;j=np.minimum(i+1,len(pts)-1);frac=(k%8)/8
    clock=((1-frac)*pts[i]+frac*pts[j])/12800;sample=clock-origin
    stance=np.where((frac==0)[:,None],fixed[i],fixed[i]&fixed[j]&(shots[i]==shots[j])[:,None])
    # An interval is always masked at an actual cut, and the source-locked opening is immutable.
    useclock=(~excluded[i])&(~excluded[j])&(clock>23.96)&((shots[i]==shots[j])|(frac==0))
    stance&=useclock[:,None];B=base.basis_sparse(sample).tocsr();n=B.shape[1]
    lock=np.unique(B[(clock<=23.96+.01)|excluded[i]].indices)
    free=np.setdiff1d(np.arange(n),lock);BF=B[:,free]
    E=eye(n,format='csr')[:,free];D=diags([1,-2,1],[0,1,2],shape=(n-2,n),format='csr')[:,free]
    # Fit increments at their true nonuniform knot supports. Exact FK is re-evaluated at every step.
    importance=np.ones(len(clock))
    if mode in ('material_separated','material_native'):
        for left,right in [(47.98,48.91),(49.37,50.23),(77.54,78.36),(117.06,117.97)]:
            for ix in np.flatnonzero((source>=left)&(source<=right)&(state!=0)&
                    (np.r_[False,state[:-1]==0]|np.r_[state[1:]==0,False])):
                importance+=13.*np.exp(-.5*((clock-source[ix])/.005)**2)
    WBF=BF.multiply(importance[:,None])
    solve=splu((BF.T@WBF+.36*(D.T@D)+.025*(E.T@E)).tocsc())
    baseline=positions(ref,base,sample);initial=baseline[-1];q=base
    knee_axis=authored_bases(ref.body.J)[0:2,:,0]
    center=cam.midpoint['values'][:,13:16]*cam.scale*ratio
    eye_c=(1-frac[:,None])*center[i]+frac[:,None]*center[j]
    t0=np.eye(3);dofs=11
    material=np.zeros((len(pts),2),bool)
    if mode in ('material_native','material_paired','material_shell','material_observed','material_guided'):
        with np.load(ROOT/('paired_native_edges.npz' if mode!='material_native' else 'dense_material_flow.npz')) as observed:material[observed['ix'],observed['foot']]=True
        if mode in ('material_shell','material_observed','material_guided'):
            with np.load(ROOT/'original_boot_envelopes.npz') as observed:material|=observed['weight'].max(2)>.5
    root_kernel=np.zeros((3,dofs));root_kernel[:,:3]=np.eye(3)
    steps=[]
    history=[]
    for outer in range(36 if mode.startswith('material_') else 7):
        root,hip,knee,ankle,R,height=baseline if outer==0 else positions(ref,q,sample)
        if not np.isfinite(height).all():raise ValueError('Invalid physical state')
        rows=stance.any(1)|((height.min(1)<-.001)&useclock)
        change=np.zeros((len(clock),dofs));ids=np.flatnonzero(rows)
        for a in range(0,len(ids),1200):
            ix=ids[a:a+1200];nn=len(ix)
            rp=np.broadcast_to(root_kernel,(nn,3,dofs));lhs=np.broadcast_to(np.diag([.09]*3+[.055,.055,.055,.065]*2),(nn,dofs,dofs)).copy()
            rhs=np.zeros((nn,dofs))
            def add(J,y,w):
                nonlocal lhs,rhs
                Jw=J*w[:,None,None] if np.ndim(w) else J*w
                lhs+=J.swapaxes(1,2)@Jw;rhs+=np.einsum('nkd,nk->nd',Jw,y)
            def image(J,X,target,w):
                ray=unit(X-eye_c[ix]);P=t0[None]-ray[:,:,None]*ray[:,None]
                add(P@J,np.einsum('nij,nj->ni',P,target-X),w)
            image(rp,root[ix],baseline[0][ix],2.8)
            for f in range(2):
                off=3+f*4
                H=hip[ix,f];K=knee[ix,f];A=ankle[ix,f]
                hipr=R[ix,f];kr=R[ix,f+2];axis=np.einsum('nij,j->ni',kr,knee_axis[f])
                Jk=rp.copy();Ja=rp.copy()
                Jk[:,:,off:off+3]=-cross_matrix(K-H)@hipr
                Ja[:,:,off:off+3]=-cross_matrix(A-H)@hipr
                Ja[:,:,off+3]=np.cross(axis,A-K)
                image(Jk,K,baseline[2][ix,f],1.6)
                image(Ja,A,baseline[3][ix,f],4.7+24.*material[i[ix],f])
                # Ankle compensates the two proximal rotations, so every rigid shoe
                # point has the same incremental displacement, including the lowest metal.
                h=height[ix,f];on=stance[ix,f]
                goal=np.where(on,-h,np.maximum(0,-h))
                w=np.where(on,520.,np.where(h<0,390.,0.))
                add(Ja[:,2:3],goal[:,None],w)
            step=np.linalg.solve(lhs,rhs[:,:,None])[:,:,0]
            scale=np.maximum(1,np.max(abs(step[:,3:]),axis=1)/.070)
            change[ix]=step/scale[:,None]
        controls=np.zeros((n,dofs));controls[free]=solve.solve(WBF.T@change)
        pos=q.position_controls.copy();rot=q.rotation_controls.copy();pos+=controls[:,:3]/ratio
        for f in range(2):
            h,kn,an=1+f,4+f,7+f;off=3+f*4
            old_chain=rot[:,h]@rot[:,kn]@rot[:,an]
            rot[:,h]=rot[:,h]@_exp(controls[:,off:off+3])
            rot[:,kn]=rot[:,kn]@_exp(controls[:,off+3,None]*knee_axis[f])
            rot[:,an]=(rot[:,h]@rot[:,kn]).transpose(0,2,1)@old_chain
        q=AbsoluteMotionCurve(base.knots,pos,rot,base.edge_reference_quaternion)
        metric=np.percentile(abs(height[stance])*100,[50,95,99,100]).tolist();steps.append(metric)
        log('articulated_contact',mode=name,step=outer,source_ground_cm=metric,peak_control_m=float(np.linalg.norm(controls[:,:3],axis=1).max()))
        history.append(metric[2]+.2*metric[-1])
        if outer>1 and metric[2]<.06 and metric[-1]<.24:break
        if outer>9 and min(history[-4:])>=min(history[:-4])*.995:break
    after=positions(ref,q,sample)[-1]
    vertical={}
    if mode in ('material_shell','material_observed','material_guided'):
        from runner_contact_closure import close
        q,vertical=close(q,B,free,clock,shots,i,j,stance,useclock,after,source,state,ratio)
        after=positions(ref,q,sample)[-1]
    closure=dict(samples=int(stance.sum()),sample_hz=400,statistics='p50,p95,p99,max',
        before_cm=np.percentile(abs(initial[stance])*100,[50,95,99,100]).tolist(),
        after_cm=np.percentile(abs(after[stance])*100,[50,95,99,100]).tolist(),steps=steps,
        worst_penetration_cm=float(max(0,-after[useclock].min())*100),source_fixed_foot_exposures=int(known.sum()),
        inferred_one_foot_exposures=int(use.sum()),branch=branch,glide=glide,continuous_vertical_correction=vertical)
    write(dest/'continuous_contact.json',closure)
    doc['contact_manifold_reconstruction']=dict(method=digest(__file__),parent=digest(parent/'candidate.npz'),result=closure,
        semantics='Shared pelvis, both hips, anatomical knee flexion, ankle counter-rotation, original camera rays. Full 400 Hz run, grade of inferred and fixed support retained.')
    write(dest/'source.json',doc);prov=json.loads(str(packet['joint_source_fit_json']));prov.pop('contact',None)
    prov.update(mode=name,source_parent=digest(parent/'candidate.npz'),continuous_contact_resolution=doc['contact_manifold_reconstruction'])
    save(dest,'candidate.npz',packet,q,ref,prov)
    with np.load(parent/'trajectory.npz') as z:traj=dict(z)
    ids=[0,1,2,4,5,7,8]
    traj.update(position=q.position_controls,rotations=q.rotation_controls[:,ids],chart=q.edge_reference_quaternion[:,ids],candidate_sha256=digest(dest/'candidate.npz'))
    np.savez_compressed(dest/'trajectory.npz',**traj)
    with np.load(parent/'modes.npz') as z:m=dict(z)
    m.update(decision=state,conditional_foot=fixed,source_fixed=known,inferred_one=use)
    np.savez_compressed(dest/'modes.npz',**m)
    fn=BladeTrajectory(dest/'trajectory.npz')
    for a in range(0,len(sample),400):
        cap=slice(a,min(len(sample),a+400))
        np.testing.assert_allclose(fn(clock[cap])['lowest_steel_m'][:,:,2],after[cap],atol=1e-8,rtol=0)
    print(closure,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
