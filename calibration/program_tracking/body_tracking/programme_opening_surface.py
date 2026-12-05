"""Resolve a stationary close-up with actual visible face, arms and skin boundary."""
import json,sys
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree

from .action_clip_input import _sha256
from .body_prior import SMPLX_MODEL
from .programme_motion_overlay import camera_nodes,Outline
from .programme_pivot_motion import ease
from .programme_seed import write_packet,log
from .programme_skin_outline import boundary
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,make_quat,quat_matrices,evaluate_fk


def clear_visible_hand(reg,out,path,closeup,version,*,sweep=False,side='left',clearance=.024):
    """Keep the measured close-up wrist on its ray and on the visible side of the torso."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from scipy.ndimage import maximum_filter1d,gaussian_filter1d
    from types import SimpleNamespace
    from rinkspace.viewer3d.data import ResultCatalog,CachedSequence
    from .programme_anatomy import skin_assignment

    s=('left','right').index(side);wrist=20+s;part=8+s;fingers=slice(25+15*s,40+15*s)
    _,clock,shots,cam=calibration(reg);ix=np.flatnonzero(cam.shot_ids==shots[0])
    fn=ProgrammeMotion(closeup);f=fn.packet;q0=f['local_quaternion'][ix]
    mat=quat_matrices(q0);root=f['pelvis_world_m'][ix];rest=f['rest'];n=len(ix)
    j,world,_,_=evaluate_fk(root,mat,f,f['mount_local_m'])
    scale=cam.info['metres_per_scene_unit'];camera=cam.midpoint['centre'][ix]*scale
    cat=ResultCatalog(reg.parents[4],config=closeup.with_suffix('')/'player/viewer3d.json')
    if cat.variants[0]['parameter_sha256']!=_sha256(closeup):raise ValueError('Wrong hand surface')
    seq=CachedSequence.from_variant(cat,cat.variants[0])
    with np.load(SMPLX_MODEL) as model:
        segment=skin_assignment(SimpleNamespace(weights=model['weights']))
        torso=np.isin(segment,[0,3,6,9,12,13,14]);faces=model['f'];faces=faces[torso[faces].sum(1)>=2]
        hand_ids=np.flatnonzero(segment==wrist)
    move=np.zeros(n)
    with np.load(closeup.with_suffix('')/'surface_interior.npz') as z:
        if str(z['parameter_sha256'])!=_sha256(closeup):raise ValueError('Wrong contact witness')
        for k in np.flatnonzero((z['frames']<n)&(z['gap']<-.012)&(np.sort(z['part'],axis=1)==[0,part]).all(1)):
            i=z['frames'][k];vertices=seq.vertices[i].astype(float);ids=z['material'][k]
            point=vertices[ids[0]] if z['part'][k,0]==part else z['barycentric'][k]@vertices[ids[1:]]
            ray=camera[i]-point;ray/=np.linalg.norm(ray)
            a,b,c=vertices[faces].transpose(1,0,2);e1=b-a;e2=c-a
            h=np.cross(ray,e2);det=(h*e1).sum(1);okay=abs(det)>1e-9;den=np.where(okay,det,1.)
            delta=point-a;u=(delta*h).sum(1)/den;cross=np.cross(delta,e1)
            v=(cross@ray)/den;distance=(e2*cross).sum(1)/den
            hit=okay&(u>=0)&(v>=0)&(u+v<=1)&(distance>0)&(distance<.32)
            if hit.any():move[i]=max(move[i],float(distance[hit].max())+clearance)
    if sweep and move.max()>0:
        # A vertex that is completely behind the torso has no intersection
        # witness until the hand re-emerges. Trace nearby hand material for
        # the entire approach and exit, including those intermediate poses.
        for i in np.flatnonzero(maximum_filter1d(move,43)>0):
            vertices=seq.vertices[i].astype(float)
            tri=vertices[faces];near=np.linalg.norm(tri.mean(1)-j[i,wrist],axis=1)<.50
            a,b,c=tri[near].transpose(1,0,2);e1=b-a;e2=c-a
            for point in vertices[hand_ids[::10]]:
                ray=camera[i]-point;ray/=np.linalg.norm(ray)
                h=np.cross(ray,e2);det=(h*e1).sum(1);okay=abs(det)>1e-10;den=np.where(okay,det,1.)
                d=point-a;u=(d*h).sum(1)/den;cross=np.cross(d,e1)
                v=(cross@ray)/den;depth=(e2*cross).sum(1)/den
                hit=okay&(u>=0)&(v>=0)&(u+v<=1)&(depth>-.013)&(depth<.23)
                if hit.any():move[i]=max(move[i],depth[hit].max()+clearance+.005)
    move=gaussian_filter1d(maximum_filter1d(move,11),2.5)
    def T(x):return torch.as_tensor(x,dtype=torch.float64,device='cuda')
    arm=[13+s,16+s,18+s,wrist]
    pose=T(mat[:,arm]);chest=T(world[:,9]);origin=T(j[:,arm[0]]);ray=camera-j[:,wrist];ray/=np.linalg.norm(ray,axis=1,keepdims=True)
    palm=np.einsum('nji,nkj->nki',world[:,wrist],j[:,fingers]-j[:,wrist,None])
    pts=np.concatenate((j[:,arm],j[:,fingers]),axis=1);_,jac=cam.with_jacobian(pts/scale,ix)
    jac=T(jac/scale);palm=T(palm);goal=T(ray*move[:,None]);source=T(pts)
    ctrl=np.arange(-6,n+9,3);b=np.exp(-.5*((np.arange(n)[:,None]-ctrl[None,:])/2.4)**2)
    basis=T(b/b.sum(1,keepdims=True));latent=torch.nn.Parameter(T(np.zeros((len(ctrl),4,3))))
    opt=torch.optim.Adam([latent],lr=.019);offset=T(rest[arm[1:]]-rest[arm[:-1]])
    def armature():
        vec=torch.einsum('nk,kbd->nbd',basis,latent);r=pose@axis_angle_to_matrix(vec)
        rot=chest@r[:,0];joints=[origin]
        for k in range(3):
            joints.append(joints[-1]+(rot@offset[k,:,None]).squeeze(-1));rot=rot@r[:,k+1]
        fingers=joints[-1][:,None]+(rot[:,None]@palm[:,:,:,None]).squeeze(-1)
        return vec,r,torch.cat((torch.stack(joints,1),fingers),1)-source
    for it in range(270):
        vec,r,dis=armature();image=(jac@dis[:,:,:,None]).squeeze(-1)
        loss=((dis[:,3:]-goal[:,None])/.012).square().mean()
        loss+=.8*(image[:,3:]/3.8).square().mean()+.28*(image[:,:3]/6.).square().mean()
        loss+=.26*(vec/.22).square().mean()+.44*(torch.diff(vec,n=2,dim=0)/.043).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if it in (130,205):
            for g in opt.param_groups:g['lr']*=.4
    _,arm_matrix,_=armature()
    with np.load(path) as parent:packet=dict(parent)
    np.testing.assert_array_equal(packet['pts'],f['pts'])
    result=packet['local_quaternion'].copy()
    # Restore the complete photographically fitted upper-body chain. This
    # includes the opposite arm whose shoulder is parented to the same spine.
    active=np.flatnonzero(move>1.e-5)
    if len(active):
        upper_bones=[3,6,9,12,13,14,15,16,17,18,19,20,21,*range(25,55)]
        local=mat.copy();local[:,arm]=arm_matrix.detach().cpu().numpy()
        end=min(n,active[-1]+20);rows=ix[:end]
        # The donor and the candidate already coincide beyond the local edit.
        alpha=ease((end-np.arange(end))/8.)
        old=quat_matrices(result[np.ix_(rows,upper_bones)]);new=local[:end,upper_bones]
        from scipy.spatial.transform import Rotation
        delta=Rotation.from_matrix((old.transpose(0,1,3,2)@new).reshape(-1,3,3)).as_rotvec().reshape(end,-1,3)
        q=make_quat(old@Rotation.from_rotvec((alpha[:,None,None]*delta).reshape(-1,3)).as_matrix().reshape(old.shape))
        ref=result[np.ix_(rows,upper_bones)];result[np.ix_(rows,upper_bones)]=np.where((q*ref).sum(2,keepdims=True)<0,-q,q)
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(packet,local_quaternion=result))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'visible_hand_depth',path=str(dest),source=_sha256(path),sha256=_sha256(dest),max_required_ray_m=float(move.max()))
    return dest


def fit(reg,out,path,mesh_parent,version,*,image_area=False,track_close_arms=False):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from rinkspace.storage import configured_data_root
    from rinkspace.viewer3d.data import ResultCatalog,CachedSequence
    sys.path.append(str(Path(configured_data_root(reg.parents[4]))/'runtime_tools/results3d/Lib/site-packages'))
    def T(v):return torch.as_tensor(v,device='cuda',dtype=torch.float32)
    record,pts,shots,c=calibration(reg);scale=c.info['metres_per_scene_unit'];fn=ProgrammeMotion(path);packet=fn.packet
    hold=np.flatnonzero(c.shot_ids==shots[0]);end=hold[-1];ix=np.arange(end+15);n=len(ix)
    taper=T(ease((ix[-1]-ix)/12.));poses=camera_nodes(c)
    cam=[{k:T(v[ix]) for k,v in cp.items() if k!='status'} for cp in poses];rt=T(c.readout_times(ix))
    shape=packet['rest'];parent=packet['parents'];ref=fn(fn.times[ix]);p=ref['joints'][:,0];j0=ref['joints'];gr=ref['rotations']
    mat=quat_matrices(packet['local_quaternion'][ix]);boot=T(packet['mount_local_m']);old=T(mat);root=T(p)
    cat=ResultCatalog(reg.parents[4],config=mesh_parent.with_suffix('')/'player/viewer3d.json')
    cache=CachedSequence.from_variant(cat,cat.variants[0])
    if str(cache.meta['variant']['parameter_sha256'])!=_sha256(mesh_parent):raise ValueError('Wrong surface cache')
    parent_state=ProgrammeMotion(mesh_parent)(fn.times[ix])
    with np.load(SMPLX_MODEL) as model:
        faces=model['f'];dominant=model['weights'].argmax(1);mesh=Outline(faces)
        tris=faces[model['lmk_faces_idx']];bary=model['lmk_bary_coords']
        if image_area:
            skin_weights=T(model['weights'])
            shaped=T(model['v_template']+np.einsum('vck,k->vc',model['shapedirs'][:,:,:10],packet['betas']))
            posedirs=T(model['posedirs'].transpose(2,0,1).reshape(486,-1).copy())
            triangles=torch.as_tensor(faces.astype('int64'),device='cuda')
    # Source correspondences come from the actual mesh, also when the
    # upstream collision repair has changed the articulated parent.
    material=np.einsum('nvji,nvj->nvi',parent_state['rotations'][:,dominant],
                       cache.vertices[ix]-parent_state['joints'][:,dominant]).astype(np.float32)
    facepos=(cache.vertices[ix][:,tris]*bary[None,:,:,None]).sum(2)
    faceoff=T(np.einsum('nji,nvj->nvi',parent_state['rotations'][:,15],facepos-parent_state['joints'][:,15,None]))
    raw=[];masks=[];rois=[]
    for shot in shots[:2]:
        with np.load(out/'subject_review'/(shot+'_limbs.npz')) as z:raw.extend(z['whole'])
        with np.load(out/'subject_review'/(shot+'_wide_mask.npz')) as z:masks.extend(z['mask_bits']);rois.extend(z['roi'])
    raw=np.nan_to_num(np.asarray(raw)[:n]);rois=np.asarray(rois)[:n];masks=np.unpackbits(np.asarray(masks)[:n],axis=-1)
    faceid=[19,21,22,24,27,28,29,30,31,33,35,36,39,42,45,48,54]
    face=raw[:,np.asarray(faceid)+23];ft=T(face[:,:,:2]);fw=T(np.clip((face[:,:,2]-1.6)/2.5,0,1))
    fi=np.asarray(faceid)-17
    bones=[16,17,18,19,20,21,1,2,4,5,7,8,25,28,34,40,43,49]
    det=[5,6,7,8,9,10,11,12,13,14,15,16,96,100,104,117,121,125]
    obs=raw[:,det];ow=np.clip((obs[:,:,2]-1.75)/2.8,0,1)
    ow*=((obs[:,:,:2]>[2,2])&(obs[:,:,:2]<[1917,1077])).all(2)
    ow[:,:2]*=.65;ow[:,6:8]*=.31
    ow[np.ix_(np.where(fn.times[ix]<34.54)[0],[8,9])]=0
    ow[np.ix_(np.where(fn.times[ix]<34.98)[0],[10,11])]=0
    targets=T(obs[:,:,:2]);ow=T(ow);shape=T(shape)
    if track_close_arms:
        # The wrist and the hand detector have separate landmarks on the
        # original exposure. Use their agreement during fast hand sweeps.
        hand=raw[:,[91,112]];wrist=obs[:,4:6]
        agreement=np.linalg.norm(wrist[:,:,:2]-hand[:,:,:2],axis=2)
        arm_weight=T(np.clip((np.minimum(wrist[:,:,2],hand[:,:,2])-1.7)/2.5,0,1)*
                     np.exp(-.5*(agreement/(5+.022*rois[:,None,2]))**2))
        wrist_target=T(.65*wrist[:,:,:2]+.35*hand[:,:,:2])
        from .programme_interior_repair import skin_points
        with np.load(mesh_parent.with_suffix('')/'surface_interior.npz') as surf:
            if str(surf['parameter_sha256'])!=_sha256(mesh_parent):raise ValueError('Wrong close-up mesh witnesses')
            use=(surf['frames']<n)&(surf['gap']<-.009)&np.isin(surf['part'],[5,6,7,8,9]).any(1)
            sf=surf['frames'][use];sj=surf['joint'][use,1];sn=T(surf['normal'][use])
            def indices(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
            skin_at=skin_points(packet,mat,sf,surf['material'][use],surf['barycentric'][use],T,indices) if len(sf) else None
    graph=[[0]]
    while graph[-1]:graph.append([k for k in range(1,55) if parent[k] in graph[-1]])
    layers=[(kids,[old.index(parent[k]) for k in kids],shape[kids]-shape[parent[kids]]) for old,kids in zip(graph,graph[1:]) if kids]
    order=np.argsort(np.concatenate(graph[:-1]));mask=np.ones((55,3));mask[[4,5],1:]=0;mask[22:]=0
    if image_area:
        mask[:]=0;mask[[3,6,9,12,13,14,15,16,17,18,19,20,21]]=1
    mask=T(mask)
    delta=torch.nn.Parameter(T(np.zeros((n,55,3))));dp=torch.nn.Parameter(T(np.zeros((n,3))))
    opt=torch.optim.Adam([{'params':[delta],'lr':.013},{'params':[dp],'lr':.0028}])
    def kine():
        angular=delta
        if image_area:
            padded=torch.cat((delta[:1].expand(2,-1,-1),delta,delta[-1:].expand(2,-1,-1)),0)
            angular=(padded[:-4]+4*padded[1:-3]+6*padded[2:-2]+4*padded[3:-1]+padded[4:])/16.
        dr=angular*mask*taper[:,None,None];loc=old@axis_angle_to_matrix(dr)
        xyz=[(root+(0 if image_area else dp*taper[:,None]))[:,None]];rr=[loc[:,:1]]
        for kids,ind,distance in layers:
            pa=rr[-1][:,ind];xyz.append(xyz[-1][:,ind]+(pa@distance[:,:,None]).squeeze(-1));rr.append(pa@loc[:,kids])
        return torch.cat(xyz,1)[:,order],torch.cat(rr,1)[:,order],loc
    def project(points):
        vel=torch.cat((points[1:2]-points[:1],.5*(points[2:]-points[:-2]),points[-1:]-points[-2:-1]))/.02
        views=[]
        for sh,cp in zip((-.5,0,.5),cam):
            xyz=((cp['rotation'][:,None]@((points+sh*rt[:,None,None]*vel)/scale-cp['centre'][:,None])[:,:,:,None]).squeeze(-1))
            xy=xyz[:,:,:2]/xyz[:,:,2:];x,y=xy.unbind(2);rad=x*x+y*y
            vv=lambda k:cp[k][:,None]
            rat=1+rad*(vv('k1')+rad*vv('k2'))
            views.append(torch.stack((vv('fx')*(x*rat+2*vv('p1')*x*y+vv('p2')*(rad+2*x*x))+vv('cx'),
                                      vv('fy')*(y*rat+vv('p1')*(rad+2*y*y)+2*vv('p2')*x*y)+vv('cy')),2))
        lo,mid,hi=views;uv=mid
        for _ in range(3):
            row=(2*uv[:,:,1:]/1079-1).clamp(-1,1)
            uv=mid+.5*row*(hi-lo)+.5*row.square()*(hi+lo-2*mid)
        return uv
    b0=project(T(ref['skates'].reshape(n,12,3))).detach().reshape(n,2,6,2)
    visible=((b0>2)&(b0<T([1917,1077]))).all(3).float()
    material_t=T(material);dfs=torch.arange(n,device='cuda')[:,None]
    orig_cont=[boundary(m) for m in masks]
    ray=T(p-poses[1]['centre'][ix]*scale);ray=ray/ray.norm(dim=1,keepdim=True)
    bind=T(ref['skates']);angle0=T(np.arctan2(mat[:,[4,5],2,1],mat[:,[4,5],1,1]))
    if image_area:
        identity=torch.eye(3,device='cuda');roi_tensor=T(rois)
        kernel=T(np.exp(-.5*(np.arange(-3,4)/.94)**2));kernel=kernel/kernel.sum()
        kernel=(kernel[:,None]*kernel[None,:])[None,None]
        yy,xx=np.mgrid[:128,:128]
        absolute=rois[:,None,None,:2]+np.stack((xx,yy),axis=-1)*rois[:,None,None,2:3]/128
        valid=T(((absolute>=[0,0])&(absolute<[1920,1080])).all(3).astype(float))
        observed_mask=T(masks.astype(float));eligible=np.flatnonzero(fn.times[ix]<35.04)
        def area_cost(j,r,local,it):
            sample=eligible[it%15::15]
            translation=j[sample]-(r[sample]@shape[:,:,None]).squeeze(-1)
            tr=torch.cat((r[sample],translation[:,:,:,None]),3)
            lbs=(skin_weights@tr.flatten(2)).reshape(len(sample),-1,3,4)
            body=shaped+((local[sample,1:]-identity).flatten(1)@posedirs).reshape(len(sample),-1,3)
            vertices=(lbs[:,:,:,:3]@body[:,:,:,None]).squeeze(-1)+lbs[:,:,:,3]
            cc=cam[1];xyz=(cc['rotation'][sample,None]@(vertices/scale-cc['centre'][sample,None])[:,:,:,None]).squeeze(-1)
            x,y=(xyz[:,:,:2]/xyz[:,:,2:]).unbind(2);r2=x*x+y*y
            def par(k):return cc[k][sample,None]
            rat=1+r2*(par('k1')+r2*par('k2'))
            uv=torch.stack((par('fx')*(x*rat+2*par('p1')*x*y+par('p2')*(r2+2*x*x))+par('cx'),
                            par('fy')*(y*rat+par('p1')*(r2+2*y*y)+2*par('p2')*x*y)+par('cy')),2)
            coord=(uv-roi_tensor[sample,None,:2])*128/roi_tensor[sample,None,2:3]
            tri=coord[:,triangles];u=tri[:,:,1]-tri[:,:,0];v=tri[:,:,2]-tri[:,:,0]
            area=(u[:,:,0]*v[:,:,1]-u[:,:,1]*v[:,:,0]).abs()/2
            # Integrate the projected area with a three-point triangle rule.
            # Bilinear splatting followed by a sub-pixel kernel provides
            # gradients at an outline without assigning it to a hidden vertex.
            points=(.5*tri+.5*tri.mean(2,keepdim=True)).flatten(1,2)
            mass=(area[:,:,None].expand(-1,-1,3)/3).flatten(1,2)
            base=points.floor().long();frac=points-base
            image=points.new_zeros((len(sample),128*128))
            for dx,dy in [(0,0),(1,0),(0,1),(1,1)]:
                x=base[:,:,0]+dx;y=base[:,:,1]+dy
                value=mass*(frac[:,:,0] if dx else 1-frac[:,:,0])*(frac[:,:,1] if dy else 1-frac[:,:,1])
                ok=(x>=0)&(y>=0)&(x<128)&(y<128)
                image=image.scatter_add(1,(y*128+x).clamp(0,128*128-1),value*ok)
            density=torch.nn.functional.conv2d(image.reshape(-1,1,128,128),kernel,padding=3)[:,0]
            prob=1-torch.exp(-1.7*density)
            fg=observed_mask[sample];v=valid[sample]
            return (1-(v*fg*prob).sum((1,2))/(v*(fg+prob-fg*prob)).sum((1,2)).clamp_min(1)).mean()
    evidence=[]
    for iteration in range(360):
        j,r,local=kine()
        if iteration in [0,65,145,245]:
            with torch.no_grad():
                vertex=j[:,dominant]+(r[:,dominant]@material_t[:,:,:,None]).squeeze(-1)
                proj=project(vertex).cpu().numpy()
            verts=[];directions=[];match=[];conf=[]
            for i in range(n):
                roi=rois[i];ratio=len(masks[i])/roi[2];ax=np.array([[ratio,0,-roi[0]*ratio],[0,ratio,-roi[1]*ratio]])
                silhouette=mesh.draw(proj[i]);crop=cv2.warpAffine(silhouette,ax,(128,128),flags=cv2.INTER_NEAREST)
                mc,mn=boundary(crop);sc,sn=orig_cont[i];u=(proj[i]-roi[:2])*ratio
                inds=[];norm=[];target=[];w=[]
                for rev in (False,True):
                    aa,an,bb,bn=(sc,sn,mc,mn) if rev else (mc,mn,sc,sn)
                    chosen=np.linspace(0,len(aa)-1,96).astype(int);dist,nearest=cKDTree(bb).query(aa[chosen],k=6)
                    dot=(bn[nearest]*an[chosen,None]).sum(-1);col=(dist+3*(1-dot)).argmin(1);pick=nearest[np.arange(96),col]
                    orig,tar=(bb[pick],aa[chosen]) if rev else (aa[chosen],bb[pick])
                    ids=cKDTree(u).query(orig)[1];normal=an[chosen] if rev else bn[pick]
                    # Several mesh vertices project onto one silhouette pixel.
                    # Use the anatomical material found by the current boundary.
                    native_tar=tar/ratio+roi[:2];native_model=orig/ratio+roi[:2]
                    ok=((native_tar>[4,4])&(native_tar<[1915,1075])&(native_model>[4,4])&(native_model<[1915,1075])).all(1)
                    weight=ok*np.maximum(0,dot[np.arange(96),col])**2
                    weight*=np.where(np.isin(dominant[ids],[0,1,2]),.42,1.)
                    weight*=np.exp(-.5*(dist[np.arange(96),col]/12)**2)
                    inds.extend(ids);norm.extend(normal);target.extend(native_tar);w.extend(weight)
                verts.append(inds);directions.append(norm);match.append(target);conf.append(w)
            ids=np.asarray(verts);bone=dominant[ids];off=material_t[dfs,ids];normal=T(np.asarray(directions));dest=T(np.asarray(match));cw=T(np.asarray(conf))
        v=j[dfs,bone]+(r[dfs,bone]@off[:,:,:,None]).squeeze(-1)
        landmarks=j[:,15,None]+(r[:,15,None]@faceoff[:,fi,:,None]).squeeze(-1)
        shoes=j[:,[7,8],None]+(r[:,[7,8],None]@boot[:,:,:,None]).squeeze(-1)
        image=project(torch.cat((v,landmarks,j[:,bones],shoes.flatten(1,2)),1))
        boundary_uv,face_uv,joint_uv,shoe_uv=torch.split(image,[ids.shape[1],len(fi),len(bones),12],1)
        gap=((boundary_uv-dest)*normal).sum(-1)
        loss=2.4*(cw*(torch.sqrt(1+(gap/4.0).square())-1)).sum()/cw.sum()
        facegap=(face_uv-ft).square().sum(2)
        loss+=3.3*(fw*(torch.sqrt(1+facegap/4.2**2)-1)).sum()/fw.sum()
        loss+=2.*(ow*(torch.sqrt(1+(joint_uv-targets).square().sum(2)/6**2)-1)).sum()/ow.sum()
        if track_close_arms:
            du=joint_uv[:,4:6]-wrist_target
            cost=torch.sqrt(1+du.square().sum(2)/4.2**2)-1
            loss+=5.5*(arm_weight*cost).sum()/arm_weight.sum().clamp_min(1)
            dv=du[1:]-du[:-1];w=torch.minimum(arm_weight[1:],arm_weight[:-1])
            loss+=1.1*(w*(torch.sqrt(1+dv.square().sum(2)/3.5**2)-1)).sum()/w.sum().clamp_min(1)
            if skin_at is not None:
                pair=skin_at(j,r,local)
                direction=(r[sf,sj]@sn[:,:,None]).squeeze(-1)
                penetration=torch.relu(.004-((pair[:,0]-pair[:,1])*direction).sum(1))
                loss+=.75*(penetration/.007).square().mean()+.18*(penetration.max()/.012).square()
        shoed=(shoe_uv.reshape_as(b0)-b0).square().sum(3)
        loss+=2.2*(visible*(torch.sqrt(1+shoed/2.3**2)-1)).sum()/visible.sum().clamp_min(1)
        hidden=T(np.clip((35.2-fn.times[ix])/.35,0,1))
        loss+=1.5*((shoes[:,:,4]-bind[:,:,4]).square().sum(2)*hidden[:,None]).mean()/.042**2
        loss+=.75*((dp*ray).sum(1)/.11).square().mean()+.8*(delta.square().sum(2).mean()/.31**2)
        d=j-T(j0);loss+=.55*torch.diff(d,n=2,dim=0).square().sum(2).mean()/.0038**2
        loss+=.7*torch.diff(delta,n=2,dim=0).square().sum(2).mean()/.037**2
        loss+=.30*torch.diff(dp,n=2,dim=0).square().sum(1).mean()/.0018**2
        if image_area:
            loss+=96.*area_cost(j,r,local,iteration)
            loss+=1.8*torch.diff(d,n=3,dim=0).square().sum(2).mean()/.0028**2
        if iteration in (0,200,359):evidence.append([iteration,float(facegap.sqrt().median().detach()),float(gap.abs().median().detach())])
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():delta[:,[4,5],0]=torch.minimum(torch.maximum(delta[:,[4,5],0],.001-angle0),2.90-angle0)
        if iteration in [140,240,305]:
            for group in opt.param_groups:group['lr']*=.52
    _,_,solved=kine();new=quat_matrices(packet['local_quaternion']);new[ix]=solved.detach().cpu().numpy();root3=packet['pelvis_world_m'].copy()
    if not image_area:root3[ix]+=dp.detach().cpu().numpy()*taper.cpu().numpy()[:,None]
    if not np.isfinite(new).all() or not np.isfinite(root3).all():raise ValueError('Nonfinite close-up')
    saved=packet['local_quaternion'].copy();updated=make_quat(new[ix])
    updated*=np.where((updated*saved[ix]).sum(2)<0,-1.,1.)[:,:,None];saved[ix]=updated
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(packet,pelvis_world_m=root3,local_quaternion=saved))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(path.parent/(version+'_phase.npz'),**dict(z))
    log(out,'opening_face_and_surface',frames=n,face_and_boundary_px=evidence,path=str(dest),sha256=_sha256(dest));return dest
