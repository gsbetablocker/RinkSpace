"""Refine rigid skates on native steel and boot motion while keeping leg lengths."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import bsr_matrix,diags,kron,eye
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from .action_clip_input import _sha256
from .programme_seed import write_packet,log
from .programme_world_motion import ProgrammeMotion,make_quat,quat_matrices,evaluate_fk
from .programme_world_fit import calibration
from .programme_world_ik import unit,swing


def block_matrix(blocks,offset=0):
    n=len(blocks)+abs(offset)
    row=np.arange(len(blocks))+max(0,-offset)
    cols=np.arange(len(blocks))+max(0,offset)
    indptr=np.r_[0,np.cumsum(np.bincount(row,minlength=n))]
    return bsr_matrix((blocks,cols,indptr),shape=(6*n,6*n)).tocsr()


def differential(offset):
    x,y,z=np.moveaxis(offset,-1,0);a=np.zeros_like(x)
    cross=np.stack((a,z,-y,-z,a,x,y,-x,a),axis=-1).reshape(*x.shape,3,3)
    return np.concatenate((np.broadcast_to(np.eye(3),cross.shape),cross/.14),axis=-1)


def end_pose(fn,p,original,f,dpos,drot,cam,*,nearest_reachable=False):
    j,R,sk,_=original;hip,knee,ankle=1+f,4+f,7+f
    start=j[:,hip];old=j[:,ankle];dest=old+dpos
    l1=np.linalg.norm(j[:,knee]-start,axis=1);l2=np.linalg.norm(old-j[:,knee],axis=1)
    camera=cam.midpoint['centre']*cam.info['metres_per_scene_unit']
    ray=unit(dest-camera);along=((start-camera)*ray).sum(1)
    radial=start-camera-along[:,None]*ray
    limit=np.maximum(l1+l2-.0001,np.linalg.norm(old-start,axis=1))
    half=np.sqrt(np.maximum(limit**2-(radial**2).sum(1),0))
    depth=np.clip(np.linalg.norm(dest-camera,axis=1),along-half,along+half)
    feasible=camera+depth[:,None]*ray
    # A near-straight limb sometimes has no reachable point on that ray.
    # Keep the correction local and let the actual residual appear in review.
    far=np.linalg.norm(feasible-dest,axis=1)>.040
    feasible[far]=dest[far]+unit(feasible[far]-dest[far])*.040
    if nearest_reachable:
        # Small material deltas already specify depth. Project directly onto
        # the reachable ball; a near-tangent camera ray can jump between its
        # intersections even when adjacent targets differ by a millimetre.
        feasible=dest
    axis=unit(feasible-start);distance=np.linalg.norm(feasible-start,axis=1).clip(abs(l1-l2)+.0001,limit)
    dest=start+axis*distance[:,None];x=(l1*l1-l2*l2+distance**2)/(2*distance)
    h=np.sqrt(np.maximum(l1*l1-x*x,0))
    pole=j[:,knee]-start;pole-=axis*(pole*axis).sum(1)[:,None]
    weak=np.linalg.norm(pole,axis=1)<.001
    pole[weak]=np.cross(axis[weak],R[weak,hip,:,0])
    middle=start+axis*x[:,None]+unit(pole)*h[:,None]
    thigh=swing(j[:,knee]-start,middle-start)@R[:,hip]
    shin=swing(old-j[:,knee],dest-middle)@R[:,knee]
    boot=Rotation.from_rotvec(drot/.14).as_matrix()@R[:,ankle]
    return (R[:,0].transpose(0,2,1)@thigh,thigh.transpose(0,2,1)@shin,shin.transpose(0,2,1)@boot)


def fit(reg,out,path,materials,events,version='world_steel11',*,image_paths=None,action_files=(),preserve_acceleration=False):
    import json
    rec,pts,names,cam=calibration(reg);fn=ProgrammeMotion(path);detail=path.with_suffix('')
    p=fn.packet['pelvis_world_m'];local=quat_matrices(fn.packet['local_quaternion'])
    mount=fn.packet['mount_local_m'];original=evaluate_fk(p,local,fn.packet,mount);n=len(pts)
    src_hash=rec['source']['sha256'];body_hash=_sha256(path)
    def load(channel,source,key):
        with np.load(source) as z:
            if str(z['source_sha256'])!=src_hash:raise ValueError(channel+' source mismatch')
            if 'parameter_sha256' in z and str(z['parameter_sha256'])!=body_hash:raise ValueError(channel+' parent mismatch')
            np.testing.assert_array_equal(z['pts'],pts)
            return z[key],z['quality']
    file=out/'subject_review/named_steel_flow.npz'
    with np.load(file) as z:
        if str(z['material_sha256'])!=_sha256(materials):raise ValueError('named line mismatch')
    named=load('named',file,'curve')
    app=load('appearance',detail/'steel_appearance.npz','curve')
    frag=load('fragments',detail/'source_fragments.npz','curve')
    ridge=load('native profile',detail/'source_steel.npz','curve')
    affine,flow=load('texture',detail/'source_boot_flow.npz','affine')
    free,free_w=load('free shoe',out/'subject_review/free_boot_flow.npz','uv')
    observed=[]
    for shot in names:
        with np.load(detail/(shot+'.npz')) as z:observed.append(z['skate6_uv'])
    native=np.concatenate(observed);scale=cam.info['metres_per_scene_unit'];frames=np.arange(n)
    D1=diags([-1.,1.],[0,1],shape=(n-1,n),format='csr')
    D2=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format='csr')
    smooth=kron(D1.T@D1,eye(6),format='csr')/.018**2+kron(D2.T@D2,eye(6),format='csr')/.006**2
    if preserve_acceleration:
        third=diags([-1.,3.,-3.,1.],[0,1,2,3],shape=(n-3,n),format='csr')
        smooth+=kron(D2.T@D2/.0026**2+third.T@third/.00155**2,eye(6),format='csr')
    events_data=json.loads(events.read_text(encoding='utf8'))
    if image_paths is not None:
        with np.load(detail/'boot_outline.npz') as z:
            if str(z['parameter_sha256'])!=body_hash:raise ValueError('Wrong boot contour')
            local_shell,normals,shift,outline_weight=[z[k] for k in ('local','normal','shift','weight')]
        with np.load(image_paths/'support_templates.npz') as z:
            np.testing.assert_array_equal(pts,z['pts']);support_uv=z['uv'];support_score=z['quality']
        with np.load(image_paths/'material_paths.npz') as z:
            np.testing.assert_array_equal(pts,z['pts']);film_uv=z['uv'][:,-12:].reshape(n,2,6,2);film_w=z['weight'][:,-12:].reshape(n,2,6)
        boot_reads=np.zeros((n,2,2));boot_scores=np.zeros((n,2))
        for document in action_files:
            data=json.loads(document.read_text(encoding='utf8'))
            if data['source_sha256']!=src_hash:raise ValueError('Wrong foot observation')
            for event in data['actions']:
                for row in event['rows']:
                    if row.get('role')=='check':continue
                    for foot,key in enumerate(['left_boot','right_boot']):
                        if key not in row['uv']:continue
                        i=int(np.searchsorted(pts,row['pts']))
                        if pts[i]!=row['pts']:raise ValueError('Missing original foot exposure')
                        for direction in (1,-1):
                            j=i;origin=np.asarray(row['uv'][key],float);sure=1.
                            for age in range(6):
                                if sure>boot_scores[j,foot]:boot_reads[j,foot]=origin;boot_scores[j,foot]=sure
                                k=j+direction
                                if not 0<=k<n or cam.shot_ids[k]!=cam.shot_ids[j]:break
                                pair=min(j,k);A=affine[pair,foot]
                                if flow[pair,foot]<.52:break
                                if direction==1:origin=A[:,:2]@origin+A[:,2]
                                else:origin=np.linalg.solve(A[:,:2],origin-A[:,2])
                                sure=min(sure*.82,flow[pair,foot]);j=k
    from .programme_world_stability import glide
    support,station,_=glide(original[2],p,fn.times,events_data)
    crop=np.zeros(n,bool)
    for e in events_data.get('lower_body_crop',[]):
        a,b=e['range'];crop|=(fn.times>=a)&(fn.times<=b)
    final=local.copy()
    for f in (0,1):
        centre=original[0][:,7+f];gear=original[2][:,f]
        ray=unit(centre-cam.midpoint['centre']*scale);depth=ray[:,:,None]*ray[:,None]
        prior=np.zeros((n,6,6));prior[:,:3,:3]=np.eye(3)/.046**2+depth/.011**2
        prior[:,3:,3:]=np.eye(3)/.048**2+(np.eye(3)-depth)/.014**2
        x=np.zeros((n,6));uvref=cam.project(gear/scale,frames)
        if image_paths is not None:
            shell_offset=np.einsum('nij,nkj->nki',original[1][:,7+f],local_shell[:,f])
            _,sj=cam.with_jacobian((centre[:,None]+shell_offset)/scale,frames)
            shellJ=np.einsum('nki,nkij->nkj',normals[:,f],sj/scale@differential(shell_offset))
        for iteration in range(5):
            rr=Rotation.from_rotvec(x[:,3:]/.14).as_matrix()
            offset=np.einsum('nij,nkj->nki',rr,gear-centre[:,None])
            xyz=centre[:,None]+x[:,:3,None].transpose(0,2,1)+offset
            uv,J=cam.with_jacobian(xyz/scale,frames);uv+=native[:,f]-uvref
            J=J@differential(offset)/scale
            H=prior.copy();b=-np.einsum('nij,nj->ni',prior,x)
            def observations(j,error,weight):
                nonlocal H,b
                w=np.broadcast_to(weight,error.shape[:-1])
                H+=np.einsum('nkia,nkib,nk->nab',j,j,w,optimize=True)
                b+=np.einsum('nkia,nki,nk->na',j,error,w,optimize=True)
            for (curve,w),precision in [(named,2.8),(app,1.6),(frag,.27),(ridge,.40)]:
                target=curve[:,f];a=uv[:,None,3:5];d=uv[:,None,4:6]-a
                delta=target[:,:,None]-a;alpha=((d*delta).sum(3)/np.maximum(.01,(d*d).sum(3))).clip(0,1)
                r=delta-alpha[:,:,:,None]*d;best=(r*r).sum(3).argmin(2)
                ii=np.arange(n)[:,None];k=np.arange(5)[None,:];alpha=alpha[ii,k,best]
                residual=r[ii,k,best];axis=unit(d[ii,0,best]);normal=np.stack((-axis[:,:,1],axis[:,:,0]),2)
                j=J[ii,3+best]*(1-alpha[:,:,None,None])+J[ii,4+best]*alpha[:,:,None,None]
                P=normal[:,:,:,None]*normal[:,:,None,:]
                P+=((alpha<.001)|(alpha>.999))[:,:,None,None]*(np.eye(2)-P)*.65
                robust=np.minimum(1.,6./np.linalg.norm(residual,axis=2).clip(.01))
                weight=(w[:,f]*~crop)[:,None]*robust*precision**2/5
                observations(P@j,(P@residual[:,:,:,None]).squeeze(3),weight)
            observations(J[:,:3],native[:,f,:3]-uv[:,:3],np.full((n,3),1/(3*5.0**2)))
            observations(J[:,:3].mean(1)[:,None],(free[:,f]-uv[:,:3].mean(1))[:,None],free_w[:,f,None]/3.5**2)
            if image_paths is not None:
                shell_err=shift[:,f]-np.einsum('nki,ni->nk',shellJ,x)
                shell_w=outline_weight[:,f]**2/np.maximum(2.,outline_weight[:,f].sum(1))[:,None]
                observations(shellJ[:,:,None],shell_err[:,:,None],shell_w/2.3**2/np.maximum(1.,abs(shell_err)/4.))
                pivot_err=support_uv[:,f]-uv[:,4]
                observations(J[:,4:5],pivot_err[:,None],support_score[:,f,None]/3.4**2/np.maximum(1.,np.linalg.norm(pivot_err,axis=1)[:,None]/9))
                foot_err=boot_reads[:,f]-uv[:,:3].mean(1)
                observations(J[:,:3].mean(1)[:,None],foot_err[:,None],boot_scores[:,f,None]/2.2**2)
                film_err=film_uv[:,f]-uv
                same=np.exp(-.5*(np.linalg.norm(film_uv[:,f]-native[:,f],axis=2)/16.)**2)
                observations(J,film_err,film_w[:,f]*same/(6*4.2**2))
            A=affine[:-1,f,:,:2];next_uv=np.einsum('nij,nkj->nki',A,uv[:-1])+affine[:-1,f,:,2][:,None]
            residual=next_uv-uv[1:];ja=-np.einsum('nij,nkjh->nkih',A,J[:-1]);jb=J[1:]
            link=(flow[:-1,f]*~crop[:-1])[:,None]*np.minimum(1.,4./np.linalg.norm(residual,axis=2).clip(.01))/(6*1.25**2)
            def normal_block(y,z):return np.einsum('nkia,nkib,nk->nab',y,z,link,optimize=True)
            H[:-1]+=normal_block(ja,ja);H[1:]+=normal_block(jb,jb)
            b[:-1]+=np.einsum('nkia,nki,nk->na',ja,residual,link,optimize=True)
            b[1:]+=np.einsum('nkia,nki,nk->na',jb,residual,link,optimize=True)
            cross=block_matrix(normal_block(ja,jb),1)
            # Constrain sideways motion on established glides in the same solve
            # as native rail evidence. Turning the skate changes the normal too.
            anchor=station[:,f,3:] if station.shape[-1]==6 else station[:,f]
            point=(xyz[:,3:]*anchor[:,:,None]).sum(1)
            point_j=(differential(offset[:,3:])*anchor[:,:,None,None]).sum(1)
            direction=xyz[:,5]-xyz[:,3];dl=np.linalg.norm(direction[:,:2],axis=1).clip(.015)
            lateral=np.stack((-direction[:,1]/dl,direction[:,0]/dl,np.zeros(n)),axis=1)
            yaw_j=(lateral[:,None]@(differential(offset[:,5])-differential(offset[:,3]))).squeeze(1)/dl[:,None]
            side=unit(lateral[:-1]+lateral[1:]);travel=np.diff(point,axis=0)
            along=(travel[:,:2]*np.stack((side[:,1],-side[:,0]),axis=1)).sum(1)
            v0=-np.einsum('ni,nij->nj',side,point_j[:-1])-.5*along[:,None]*yaw_j[:-1]
            v1=np.einsum('ni,nij->nj',side,point_j[1:])-.5*along[:,None]*yaw_j[1:]
            residual=-(side*travel).sum(1)
            w=np.minimum(support[:-1,f],support[1:,f])**2/(.02*.09)**2
            H[:-1]+=v0[:,:,None]*v0[:,None,:]*w[:,None,None]
            H[1:]+=v1[:,:,None]*v1[:,None,:]*w[:,None,None]
            b[:-1]+=v0*(residual*w)[:,None];b[1:]+=v1*(residual*w)[:,None]
            cross+=block_matrix(v0[:,:,None]*v1[:,None,:]*w[:,None,None],1)
            system=block_matrix(H)+cross+cross.T+smooth
            dx=spsolve(system,b.ravel()-smooth@x.ravel()).reshape(n,6)
            x+=dx*.90
            for sl,limit in ((slice(0,3),.078),(slice(3,6),.068)):
                vals=x[:,sl];vals*=np.minimum(1.,limit/np.linalg.norm(vals,axis=1).clip(.00001))[:,None]
            x[crop]=0
        changes=end_pose(fn,p,original,f,x[:,:3],x[:,3:],cam)
        for bone,rot in zip((1+f,4+f,7+f),changes):final[:,bone]=rot
        log(out,'continuous_steel_adjustment',foot=('left','right')[f],parameter_sha256=body_hash,
            translation_p95_m=float(np.percentile(np.linalg.norm(x[:,:3],axis=1),95)))
    from .programme_knee_transport import adjust
    from .programme_world_fit import source_inputs
    src=source_inputs(out,names,pts,reassociate=True)
    if image_paths is None:final=adjust(p,final,fn.packet,mount,cam,src)
    else:
        from .programme_transport_stability import repair
        final=repair(p,final,fn.packet,anatomy_only=True)
    packet=dict(fn.packet,local_quaternion=make_quat(final))
    result=path.parent/(version+'.npz');write_packet(result,**packet)
    phase_file=path.parent/(path.stem+'_phase.npz')
    with np.load(phase_file) as z:write_packet(result.parent/(version+'_phase.npz'),**dict(z))
    log(out,'world_pass_complete',frames=n,path=str(result),sha256=_sha256(result))
    return result
