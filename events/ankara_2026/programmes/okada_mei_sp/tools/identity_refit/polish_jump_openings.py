"""Clear the remaining inter-frame contacts with smooth, compact IK corrections."""
import numpy as np
from pathlib import Path
import shutil
from jump_exit_bilateral import Legs,JOINTS,EXITS,BASE,OUT as INPUT
from jump_exit_refit import fade,continuous_quats
from joint_source_objective import tensor as T
from review_jump_exit import intersections
from runner_image_review import WORK,write,digest,read_json
from query_single_motion import ProgrammeMotion
from jump_exit_surface import log
from scipy.spatial.transform import Rotation

OUT=WORK/'opening_checked'


def interval(t,a,b,width):
    return fade((t-a+width)/width)*fade((b+width-t)/width)


def controls(S,t,model,terms):
    G=S.G.cpu().numpy();J=S.J.cpu().numpy()
    unit=lambda v:v/np.maximum(1e-12,np.linalg.norm(v,axis=-1,keepdims=True))
    rayix=np.abs(t[:,None]-model.pts[None]/12800.).argmin(1)
    camera=model.camera.midpoint['values'][rayix,13:16]*model.camera.scale*model.ref.binding.ratio
    sight=unit(J[:,7]+S.P.cpu().numpy()-camera)
    leg=unit(J[:,7]-J[:,1])
    depth=unit(np.cross(leg,sight));side=unit(np.cross(leg,G[:,0,:,0]))
    def local(x):return (G[:,1].transpose(0,2,1)@x[...,None])[...,0]
    basis=np.stack([local(leg),local(depth),local(side)],1)
    c=np.zeros((len(t),9))
    for a,b,width,delta in terms:
        l,r,tw,d,s,k=delta;w=interval(t,a,b,width)
        c[:,:3]+=w[:,None]*(basis[:,0]*l+basis[:,1]*d+basis[:,2]*s)
        c[:,3]+=w*k;c[:,7]+=w*r;c[:,8]+=w*tw
    return T(c)


def counts(S,pts,ii):
    out=np.zeros(len(ii),int)
    cpu=pts.detach().cpu().numpy()
    for j,i in enumerate(ii):
        v=cpu[i];tri=[v[f] for f in S.faces]
        for l,r in ((0,1),(0,3),(2,1),(2,3)):out[j]+=len(intersections(tri[l],tri[r])[0])
    return out


def repair_group(m,case,all_terms,stamps):
    name,lo,hi,on,ext=case
    a,b=min(stamps)-.00375,max(stamps)+.00375;width=.034
    t=np.arange(np.ceil(max(lo,a-width-.002)*800),np.floor(min(hi,b+width+.002)*800)+1)/800
    S=Legs(m,t);active=np.flatnonzero(t>=on-1e-8)
    base=controls(S,t,m,all_terms)
    def test(c,ii):
        pts=S.geometry(c)[3];return counts(S,pts,ii)
    history=test(base,active)
    before=(np.count_nonzero(history),history.sum())
    if before[0]==0:return None
    idx=active[history>0]
    probes=np.unique(np.r_[idx[np.linspace(0,len(idx)-1,min(5,len(idx))).round().astype(int)],idx[history[history>0].argmax()]])
    # Pole swivels preserve both ankle centres and orientations. A small
    # camera-ray swing is admitted when the two rigid skates themselves overlap.
    directions=[(1,0,0,0,0,0),(0,1,0,0,0,0),(1,-1,0,0,0,0),(1,1,0,0,0,0),
                (0,0,1,0,0,0),(0,0,0,1,0,0),(0,0,0,0,1,0),(0,0,0,0,0,1),
                (1,1,0,.5,0,0),(1,-1,0,.5,0,0),(0,1,0,-1,0,0),(0,-1,0,-1,0,0),
                (1,0,0,-1,0,0),(1,0,0,0,-1,0),(-1,0,0,-1,.5,0),
                (0,0,0,1,.65,0),(0,0,0,1,-.65,0),(0,0,0,1,0,-.6)]
    best=before;winner=None
    for deg in [1.,2.5,5.,8.,12.,18.,25.,35.]:
        viable=[]
        for direction in directions:
            for sign in (1.,-1.):
                delta=np.deg2rad(deg)*sign*np.asarray(direction)
                # Keep the image-registered shoe pose. The two swivels and
                # the support thigh twist preserve both boot centres exactly.
                if any(direction[3:]):continue
                term=(a,b,width,delta);v=base+controls(S,t,m,[term]);probe=test(v,probes)
                n=np.count_nonzero(probe)
                if n<len(probes) or probe.sum()<history[history>0].max():
                    # Prefer shifts that keep the rigid skate and its pixels still.
                    cost=np.linalg.norm(delta*np.array([1,1,1.8,3,4,3]))
                    viable.append((n,probe.sum(),cost,term))
        viable.sort(key=lambda x:x[:3])
        for _,_,_,term in viable[:10]:
            v=base+controls(S,t,m,[term]);hits=test(v,active)
            key=(np.count_nonzero(hits),hits.sum())
            if key<best:best=key;winner=term
            if not key[0]:break
        if not best[0]:break
    log('local sweep',jump=name,seconds=[a,b],before=list(map(int,before)),after=list(map(int,best)),
        correction_degrees=None if winner is None else np.rad2deg(winner[3]).round(2).tolist())
    return winner


def extract(case,m,parent,diagnostics):
    name,lo,hi,on,ext=case
    bad=[x['t'] for x in diagnostics if x['t']>=on-1e-8 and any(x['crossings'])]
    terms=[]
    if bad:
        grouped=np.split(np.array(bad),np.flatnonzero(np.diff(bad)>.026)+1)
        for group in grouped:
            for _ in range(3):
                term=repair_group(m,case,terms,group)
                if term is None:break
                terms.append(term)
    # Keep the preceding continuous solution verbatim away from correction
    # support. Its original cubic polynomials are preserved by knot insertion.
    with np.load(INPUT/'candidate.npz') as z:
        i=[v[0] for v in EXITS].index(name);a,b=z['csk_exit_offsets'][i:i+2];old=z['csk_exit_seconds'][a:b].copy();dq=z['csk_exit_quat_d1'][i]
        oq=z['csk_exit_quat'][a:b]
    if not terms:return old,oq,dq,[]
    from scipy.interpolate import CubicSpline
    spline=CubicSpline(old,oq,bc_type=((1,dq[0]),(1,dq[1])))
    tt=np.unique(np.round(np.concatenate([old+m.start]+[np.arange(np.ceil((a-w)*800),np.floor((b+w)*800)+1)/800 for a,b,w,_ in terms]),10))
    t=tt-m.start
    active=np.any(np.stack([interval(tt,a,b,w)>0 for a,b,w,_ in terms]),axis=0)
    q=spline(t)
    for ii in np.array_split(np.flatnonzero(active),max(1,int(active.sum()/80)+1)):
        if not len(ii):continue
        S=Legs(m,tt[ii]);loc=S.geometry(controls(S,tt[ii],m,terms),full=False)[2].cpu().numpy()
        val=Rotation.from_matrix(loc.reshape(-1,3,3)).as_quat().reshape(len(ii),6,4)
        q[ii]=val*np.where((val*q[ii]).sum(-1)>=0,1.,-1.)[...,None]
    return t,q,dq,[[a,b,w,np.rad2deg(d).tolist()] for a,b,w,d in terms]


def run(audit=None):
    OUT.mkdir(exist_ok=True);m=ProgrammeMotion(INPUT);parent=ProgrammeMotion(BASE)
    diag=read_json(audit or WORK/'flip_exit/opening_replay_leg_surfaces.json');assert diag['model']==digest(INPUT/'candidate.npz')
    ts=[];qs=[];ds=[];off=[0];rep={}
    for case in EXITS:
        t,q,d,terms=extract(case,m,parent,diag['cases'][case[0]]['rows'])
        ts.extend(t);qs.extend(q);ds.append(d);off.append(len(ts));rep[case[0]]=terms
    note=read_json(INPUT/'fit_summary.json');note['jump_exit_refit'].update(subframe_method=digest(Path(__file__)),subframe_parent=digest(INPUT/'candidate.npz'),subframe_corrections=rep)
    record=read_json(INPUT/'source.json');record['single_programme_joint_trajectory']=note
    write(OUT/'source.json',record);write(OUT/'fit_summary.json',note)
    for name in ('candidate','trajectory'):
        with np.load(INPUT/(name+'.npz')) as z:p=dict(z)
        p.update(csk_exit_seconds=ts,csk_exit_offsets=off,csk_exit_quat=qs,csk_exit_quat_d1=ds)
        p['source_evidence_sha256' if name=='candidate' else 'candidate_sha256']=digest(OUT/('source.json' if name=='candidate' else 'candidate.npz'))
        tmp=OUT/(name+'.pending.npz');np.savez_compressed(tmp,**p);tmp.replace(OUT/(name+'.npz'))
    for name in ('modes.npz','visible_observations.npz','QUERY_POSE.cmd'):shutil.copyfile(INPUT/name,OUT/name)
    log('subframe saved',key=digest(OUT/'candidate.npz'))


def restore_source_pixels():
    """Reconcile the last visible flight exposures to their registered shoe rays."""
    from scipy.interpolate import CubicSpline, CubicHermiteSpline
    from calibration.program_tracking.body_tracking.continuous_skate_mount import _swing,_unit
    from jump_exit_refit import rotate_np
    source=OUT;folder=WORK/'jump_release';folder.mkdir(exist_ok=True)
    m=ProgrammeMotion(source);parent=ProgrammeMotion(BASE)
    rest=m.ref.body.J*m.ref.body.scale*m.ref.binding.ratio;b1=rest[4]-rest[1];b2=rest[7]-rest[4]
    times=[];quats=[];slopes=[];offset=[0]
    with np.load(source/'candidate.npz') as z:
        for j,(name,lo,hi,on,ext) in enumerate(EXITS):
            a,b=z['csk_exit_offsets'][j:j+2];old=z['csk_exit_seconds'][a:b]
            dq=z['csk_exit_quat_d1'][j];spline=CubicSpline(old,z['csk_exit_quat'][a:b],bc_type=((1,dq[0]),(1,dq[1])))
            tt=np.unique(np.round(np.r_[old+m.start,np.arange(round(lo*800),round(on*800)+1)/800.],10))
            t=tt-m.start;q=spline(t);use=tt<on-1e-7
            u=tt[use];current=m(u,surface=False);prior=parent(u,surface=False)
            w=fade((u-lo)/(on-lo))
            align=fade((u-(on-.055))/.055)
            left=JOINTS[:3]-1
            R=current['body_local_rotation'][:,left];P=prior['body_local_rotation'][:,left]
            def interp(A,B,w):
                v=Rotation.from_matrix((A.swapaxes(-1,-2)@B).reshape(-1,3,3)).as_rotvec().reshape(*A.shape[:-2],3)
                return A@Rotation.from_rotvec((w.reshape(len(w),*([1]*(v.ndim-1)))*v).reshape(-1,3)).as_matrix().reshape(A.shape)
            ref=interp(P,R,w)
            ci=np.abs(u[:,None]-m.pts[None]/12800.).argmin(1)
            C=m.camera.midpoint['values'][ci,13:16]*m.camera.scale*m.ref.binding.ratio
            ray=_unit(prior['blade_centerline_m'][:,0,40]-C)
            oldank=prior['native22_m'][:,7];newank=current['native22_m'][:,7];hip=current['native22_m'][:,1];root=current['root_rotation']
            priorG=root@P[:,0]@P[:,1]@P[:,2];newG=root@R[:,0]@R[:,1]@R[:,2]
            skate=interp(priorG,newG,align)
            # Join the depth residual and its velocity at touchdown in world
            # coordinates. Rotating each frame's old pose first can send the
            # blade away from the landing and back within a single exposure.
            h=.0001
            boundary=np.array([on-h,on,on+h])
            mid=lambda packet:packet['blade_centerline_m'][:,0,40]
            d=mid(m(boundary,surface=False))-mid(parent(boundary,surface=False))
            zero=np.zeros(3)
            curve=CubicHermiteSpline([lo,on],[zero,d[1]],[zero,(d[2]-d[0])/(2*h)])
            shift=curve(u)
            shift_ray=ray*(shift*ray).sum(1,keepdims=True)
            # Transverse image position follows the registered steel until
            # the observed pose changes into the opening. Depth is continuous.
            shift=shift_ray+align[:,None]*(shift-shift_ray)
            lever=rotate_np(priorG.swapaxes(-1,-2),mid(prior)-oldank)
            dst=mid(prior)+shift-rotate_np(skate,lever)
            # Keep the target on the same camera ray if it reaches full extension.
            v=dst-hip;ax=(v*ray).sum(-1);rad=np.linalg.norm(b1)+np.linalg.norm(b2)
            l=np.sqrt(np.maximum(0,rad**2-(v*v).sum(-1)+ax*ax))
            dst+=ray*np.clip(0.,-ax-l,-ax+l)[:,None]
            rel=rotate_np(root.transpose(0,2,1),dst-hip)
            bent=rotate_np(ref[:,1],b2)
            A=b1[1]*bent[:,1]+b1[2]*bent[:,2];B=b1[2]*bent[:,1]-b1[1]*bent[:,2]
            alpha=np.arctan2(B,A)
            rhs=(np.sum(rel*rel,1)-b1@b1-b2@b2)*.5-b1[0]*bent[:,0]
            arc=np.arccos(np.clip(rhs/np.hypot(A,B),-1,1))
            sols=np.stack([alpha-arc,alpha+arc],1);flex=np.arctan2(ref[:,1,2,1],ref[:,1,2,2])
            cost=abs(sols)+25*np.maximum(-.018-(flex[:,None]+sols),0)
            shift=sols[np.arange(len(u)),cost.argmin(1)]
            knee=Rotation.from_rotvec(shift[:,None]*np.array([1,0,0])).as_matrix()@ref[:,1]
            thigh=_swing(rotate_np(ref[:,0],b1+rotate_np(knee,b2)),rel)@ref[:,0]
            ankle=(root@thigh@knee).swapaxes(-1,-2)@skate
            cleaned=np.stack([thigh,knee,ankle],1);cleaned[w<1e-8]=P[w<1e-8]
            val=continuous_quats(cleaned);q[use,:3]=val*np.where((val*q[use,:3]).sum(-1)>=0,1.,-1.)[...,None]
            times.extend(t);quats.extend(q);slopes.append(dq);offset.append(len(times))
    note=read_json(source/'fit_summary.json');note['jump_exit_refit'].update(source_ray_method=digest(Path(__file__)),source_ray_parent=digest(source/'candidate.npz'))
    doc=read_json(source/'source.json');doc['single_programme_joint_trajectory']=note
    write(folder/'source.json',doc);write(folder/'fit_summary.json',note)
    for name in ('candidate','trajectory'):
        with np.load(source/(name+'.npz')) as z:p=dict(z)
        p.update(csk_exit_seconds=times,csk_exit_offsets=offset,csk_exit_quat=quats,csk_exit_quat_d1=slopes)
        p['source_evidence_sha256' if name=='candidate' else 'candidate_sha256']=digest(folder/('source.json' if name=='candidate' else 'candidate.npz'))
        tmp=folder/(name+'.pending.npz');np.savez_compressed(tmp,**p);tmp.replace(folder/(name+'.npz'))
    for name in ('modes.npz','visible_observations.npz','QUERY_POSE.cmd'):shutil.copyfile(source/name,folder/name)
    log('source ray saved',model=digest(folder/'candidate.npz'))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--source-rays',action='store_true')
    parser.add_argument('--final-clearance',action='store_true')
    args=parser.parse_args()
    if args.final_clearance:
        INPUT=WORK/'jump_skate_release';OUT=WORK/'jump_opening_motion'
        run(INPUT/'jump_skate_release_leg_surfaces.json')
    elif args.source_rays:restore_source_pixels()
    else:run()
