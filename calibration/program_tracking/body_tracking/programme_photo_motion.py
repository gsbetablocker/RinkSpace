"""Source-clock pose refinement using visible boot outlines, runner edges and image motion."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _official_frames, _sha256
from .programme_seed import log, write_packet
from .programme_subject_evidence import load as subject_evidence
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, make_quat, quat_matrices
from .programme_world_player import equipment


BODY_IDS=np.array([16,17,18,19,20,21,1,2,4,5,7,8])
NORMALS=np.column_stack((np.cos(np.arange(16)*np.pi/8),np.sin(np.arange(16)*np.pi/8)))


def native_pose(out,packet,pts,shots):
    values=[]
    for shot in dict.fromkeys(shots):
        with np.load(out/shot/'shoe_evidence'/'wholebody.npz') as z:
            np.testing.assert_array_equal(z['pts'],pts[shots==shot])
            if str(z['source_sha256'])!=str(packet['source_sha256']):
                raise ValueError('Wrong source in physical-side pose observations')
            values.append(z['raw'])
    observed=np.concatenate(values)
    correct=subject_evidence(packet,out,pts,shots)
    if correct is not None:observed[correct['ids']]=correct['whole']
    return observed


def limb_flow(reg,out,path):
    record,pts,_,cam=calibration(reg)
    model=ProgrammeMotion(path);raw=native_pose(out,model.packet,pts,cam.shot_ids)[:,5:17]
    move=np.zeros((len(pts),12,2));quality=np.zeros((len(pts),12))
    # Track original features from inside the athlete's source silhouette.
    # Median patch translation is evidence for movement, not a label for an obscured pivot.
    corrected=subject_evidence(model.packet,out,pts,cam.shot_ids)
    overrides={} if corrected is None else {i:(b,r) for i,b,r in zip(corrected['mask_ids'],corrected['mask_bits'],corrected['roi'])}
    cv2.setNumThreads(2)
    for shot in dict.fromkeys(cam.shot_ids):
        ix=np.flatnonzero(cam.shot_ids==shot)
        with np.load(out/'subject_review'/(shot+'_mask.npz')) as z:bits,rois=z['mask_bits'],z['roi']
        prev=None
        for k,(index,(stamp,bgr)) in enumerate(zip(ix,_official_frames(record['source']['path'],pts[ix]),strict=True)):
            if pts[index]!=stamp:raise ValueError('Changed native pose clock')
            gray=cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),(960,540),interpolation=cv2.INTER_AREA)
            if prev is not None and len(points):
                options=dict(winSize=(17,17),maxLevel=3,criteria=(3,20,.03))
                now,ok,_=cv2.calcOpticalFlowPyrLK(prev,gray,points,None,**options)
                back,ok2,_=cv2.calcOpticalFlowPyrLK(gray,prev,now,None,**options)
                d=(now-points)[:,0]*2
                good=ok[:,0].astype(bool)&ok2[:,0].astype(bool)&(np.linalg.norm(back-points,axis=2)[:,0]<.75)
                for j in range(12):
                    mask=(labels==j)&good
                    if mask.sum()<3:continue
                    v=np.median(d[mask],axis=0);spread=np.linalg.norm(d[mask]-v,axis=1)
                    support=np.count_nonzero(spread<3)
                    if support<3 or np.linalg.norm(v)>125:continue
                    move[index,j]=v;quality[index,j]=min(1,support/6)*np.exp(-np.median(spread)/3)
            srcbits,roi=overrides.get(index,(bits[k],rois[k]))
            matte=np.unpackbits(srcbits,axis=1);xy=raw[index,:,:2]/2
            pts2=[];parts=[]
            for j,(x,y) in enumerate(xy):
                if not np.isfinite([x,y]).all() or raw[index,j,2]<1.8 or not (4<x<956 and 4<y<536):continue
                rad=int(np.clip(roi[2]*.023,6,18))
                left,top=np.maximum(0,np.rint([x-rad,y-rad]).astype(int));right,bottom=np.minimum([960,540],np.rint([x+rad+1,y+rad+1]).astype(int))
                u=np.floor(((np.arange(left,right)+.5)*2-roi[0])*matte.shape[1]/roi[2]).astype(int)
                v=np.floor(((np.arange(top,bottom)+.5)*2-roi[1])*matte.shape[0]/roi[2]).astype(int)
                mask=(u>=0)&(u<matte.shape[1]);valid=mask[None]&(v[:,None]>=0)&(v[:,None]<matte.shape[0])
                mask=(valid&matte[v.clip(0,matte.shape[0]-1)[:,None],u.clip(0,matte.shape[1]-1)].astype(bool)).astype('uint8')
                pts0=cv2.goodFeaturesToTrack(gray[top:bottom,left:right],9,.032,2.8,mask=mask,blockSize=3)
                if pts0 is not None:
                    pts2.extend(pts0[:,0]+[left,top]);parts.extend([j]*len(pts0))
            prev=gray;points=np.asarray(pts2,np.float32).reshape(-1,1,2);labels=np.asarray(parts)
        log(out,'native_limb_material_flow',shot=str(shot),frames=len(ix),located=int(np.count_nonzero(quality[ix])))
    dest=path.with_suffix('')/'limb_material_flow.npz'
    write_packet(dest,pts=pts,move=move,quality=quality,source_sha256=record['source']['sha256'],
                 parent_sha256=_sha256(path),body_ids=BODY_IDS)
    return dest


def outlines(masks,photo,skates):
    """Project the photographed mask onto image directions, rejecting shared/ambiguous crops."""
    bits,roi,score=masks['mask_bits'],masks['roi'],masks['quality']
    bounds=np.zeros((*score.shape,len(NORMALS)));weight=np.zeros_like(score)
    centre=masks['uv'];foot=photo[:,17:23].reshape(-1,2,3,3)
    for i,s in zip(*np.where(score>.34)):
        if (np.linalg.norm(centre[i,s]-centre[i,1-s])<.21*roi[i,s,2] and score[i,1-s]>.34):continue
        x,y,size=roi[i,s];mask=np.unpackbits(bits[i,s],axis=1);v,u=np.nonzero(mask)
        native=(np.column_stack((u,v))+.5)*size/mask.shape[0]+[x,y]-.5
        if len(native)<18 or np.any(native.min(0)<1) or np.any(native.max(0)>[1918,1078]):continue
        mid=centre[i,s];span=np.ptp(native,axis=0).max()
        obs=foot[i,s];valid=(obs[:,2]>1.65)&np.isfinite(obs).all(1)
        if not valid.any():continue
        near=np.linalg.norm(obs[valid,:2].mean(0)-mid)
        if near>max(19.,.76*span):continue
        other=foot[i,1-s];valid_other=(other[:,2]>2)&np.isfinite(other).all(1)
        if valid_other.any() and np.linalg.norm(other[valid_other,:2].mean(0)-mid)<near+.20*span:continue
        if np.linalg.norm(skates[i,s,:3].mean(0)-mid)>max(65,.95*span):continue
        bounds[i,s]=np.quantile(native@NORMALS.T,.992,axis=0)
        weight[i,s]=np.clip((score[i,s]-.34)/.49,0,1)/(1+(near/max(14,.52*span))**4)
    return bounds,weight


def source_points(state,shell):
    joints=state['joints'];rot=state['rotations']
    body=joints[:,BODY_IDS]
    fingers=joints[:,[25,28,31,34,37,40,43,46,49,52]]
    boots=joints[:,[7,8],None]+np.einsum('nfij,fkj->nfki',rot[:,[7,8]],shell)
    return np.concatenate((body,fingers,boots.reshape(len(body),-1,3),state['skates'].reshape(len(body),12,3)),axis=1)


def material_reads(files,clock,shots,source,search_uv):
    """Fixed exposure, foot and endpoint roles. A visible fragment only constrains a line."""
    frames=[];sides=[];ends=[];full=[];opening=[]
    for file in files:
        doc=json.loads(file.read_text(encoding='utf8'))
        if doc['source_sha256']!=source:raise ValueError('Shoe measurements use a different source')
        for row in doc.get('samples',[]):
            if row.get('role')!='fit':continue
            points=row.get('ends_uv',row.get('segment',row.get('steel',row.get('visible_rail_uv'))))
            if points is None or len(points)!=2:continue
            i=np.searchsorted(clock,row['pts']);pair=np.array(points)
            if clock[i]!=row['pts'] or row.get('shot',shots[i])!=shots[i]:raise ValueError('Unbound shoe measurement')
            if 'foot' in row:s=('left','right').index(row['foot'])
            else:s=np.linalg.norm(search_uv[i][:,[3,5]].mean(1)-pair.mean(0),axis=1).argmin()
            ref=search_uv[i,s,[3,5]]
            if np.linalg.norm(pair[::-1]-ref)<np.linalg.norm(pair-ref):pair=pair[::-1]
            frames.append(i);sides.append(s);ends.append(pair);full.append('ends_uv' in row or 'visible_rail_uv' in row)
            opening.append('visible_rail_uv' in row)
    return np.asarray(frames),np.asarray(sides),np.asarray(ends),np.asarray(full),np.asarray(opening)


def prepare(reg,out,path,reference,mask_file,read_files):
    rec,pts,_,cam=calibration(reg);model=ProgrammeMotion(path)
    p=model.packet;source=rec['source']['sha256'];n=len(pts)
    if source!=str(p['source_sha256']) or rec['camera']['sha256']!=str(p['camera_sha256']):
        raise ValueError('Motion, source and camera disagree')
    np.testing.assert_array_equal(p['pts'],pts)
    photo=native_pose(out,p,pts,cam.shot_ids)
    shell=equipment(p)[:,:14];xyz=[];uv=[];jac=[]
    for start in range(0,n,160):
        ix=np.arange(start,min(start+160,n));points=source_points(model(model.times[ix]),shell)
        scale=cam.info['metres_per_scene_unit']
        image,derivative=cam.with_jacobian(points/scale,ix)
        xyz.extend(points);uv.extend(image);jac.extend(derivative/scale)
    xyz,uv,jac=map(np.asarray,(xyz,uv,jac))
    folder=reference.with_suffix('');parent=_sha256(reference)
    with np.load(mask_file) as mask,np.load(folder/'runner_material_flow.npz') as flow,np.load(folder/'limb_material_flow.npz') as limb,np.load(folder/'steel_appearance.npz') as steel:
        for z,key in ((mask,'search_parent_sha256'),(flow,'parameter_sha256'),(limb,'parent_sha256'),(steel,'parameter_sha256')):
            np.testing.assert_array_equal(z['pts'],pts)
            if str(z[key])!=parent or str(z['source_sha256'])!=source:raise ValueError('Different image or search geometry')
        base_gear=uv[:,-12:].reshape(n,2,6,2)
        bounds,bw=outlines(mask,photo,base_gear)
        manual=material_reads(read_files,pts,cam.shot_ids,source,base_gear)
        dest=path.with_suffix('')/'photo_factors.npz'
        write_packet(dest,pts=pts,source_sha256=source,parameter_sha256=_sha256(path),mask_sha256=_sha256(mask_file),
                     pixel=uv.astype('f'),xyz=xyz.astype('f'),jac=jac.astype('f'),bounds=bounds.astype('f'),bound_weight=bw.astype('f'),
                     photo=photo,shoe_flow=flow['flow'],shoe_flow_weight=flow['weight'],shoe_lags=flow['lags'],
                     limb_flow=limb['move'],limb_weight=limb['quality'],steel=steel['curve'],steel_weight=steel['quality'],
                     manual_frames=manual[0],manual_feet=manual[1],manual_uv=manual[2],manual_full=manual[3],manual_opening=manual[4],
                     reads_sha256=[_sha256(file) for file in read_files],shots=cam.shot_ids)
    log(out,'whole_programme_photo_factors',path=str(dest),frames=n,boot_outlines=(bw>0).sum(axis=0).tolist(),
        named_fit_reads=len(manual[0]))
    return dest


def _skin_barrier(p,local,joints,world,measured,T,I):
    """Keep the moving limbs on the source-supported side of actual skin contacts."""
    import torch
    from .programme_interior_repair import skin_points
    rows=[];mat=[];bary=[];norm=[];gap=[];bone=[]
    for path in measured:
        with np.load(path.with_suffix('')/'surface_interior.npz') as z:
            if str(z['parameter_sha256'])!=_sha256(path):raise ValueError('Wrong reviewed mesh in pose fit')
            # The deepest contact on either side of a limb pair has priority.
            chosen=[];seen={};frame=z['frames'];part=z['part']
            for k in np.argsort(z['gap']):
                key=(frame[k],*part[k])
                if seen.get(key,0)>=2:continue
                seen[key]=seen.get(key,0)+1;chosen.append(k)
            k=np.asarray(chosen,int)
            rows.extend(z['frames'][k]);mat.extend(z['material'][k]);bary.extend(z['barycentric'][k])
            norm.extend(z['normal'][k]);gap.extend(z['gap'][k]);bone.extend(z['joint'][k,1])
    rows=np.asarray(rows,int);norm=np.asarray(norm);gap=np.asarray(gap)
    evaluate=skin_points(p,local,rows,np.asarray(mat),np.asarray(bary),T,I)
    fr,body=I(rows),I(bone);direction=T(norm);penetration=T(gap)
    def relative(pos,mats,loc):
        pair=evaluate(pos,mats,loc)
        return (mats[fr,body].transpose(1,2)@(pair[:,0]-pair[:,1])[:,:,None])[:,:,0]
    base=relative(T(joints),T(world),T(local)).detach()
    # A different side of the same folded limb may have become the nearest
    # exit. Preserve the earlier relative ordering in the recipient's frame.
    displacement=base-penetration[:,None]*direction
    n=torch.where(((base*direction).sum(1)<-.008)[:,None]&(displacement.norm(dim=1)>.012)[:,None],
                  displacement/displacement.norm(dim=1,keepdim=True).clamp_min(1.e-8),direction)
    old=(base*n).sum(1);bad=penetration*(direction*n).sum(1)
    target=torch.minimum(old-.0015,torch.where((old-bad)>.01,bad-penetration+.006,torch.full_like(old,.001)))
    def loss(pos,mats,loc):
        signed=(relative(pos,mats,loc)*n).sum(1)
        v=torch.relu(target-signed)
        near=v.new_zeros(len(joints)).scatter_reduce(0,fr,v,reduce='amax')
        return (v/.004).square().mean()+.65*(torch.topk(near,max(1,len(joints)//70)).values/.005).square().mean()
    return loss


def _part_guard(p,joints,world,T,I):
    """Use the reference limb order in close folds, including nearby exposures without crossings."""
    import torch
    from .body_prior import SMPLX_MODEL
    rest=p['rest'];centres=[];bones=[];radii=[];groups=[]
    with np.load(SMPLX_MODEL) as z:
        shaped=z['v_template']+z['shapedirs'][:,:,:10]@p['betas'];weight=z['weights']
    chains=[(0,3,'torso'),(3,6,'torso'),(6,9,'torso'),(9,12,'torso'),(12,15,'head'),
            (1,4,'legL'),(2,5,'legR'),(4,7,'legL'),(5,8,'legR'),
            (16,18,'armL'),(17,19,'armR'),(18,20,'armL'),(19,21,'armR'),
            (20,28,'handL'),(21,43,'handR'),(7,10,'shoeL'),(8,11,'shoeR')]
    for a,b,name in chains:
        arm=rest[b]-rest[a];length=np.linalg.norm(arm);direction=arm/length
        local=shaped[weight[:,a]>.16]-rest[a]
        fraction=local@direction/length
        for f in (.18,.5,.82):
            chosen=np.argsort(abs(fraction-f))[:min(45,len(local))]
            lateral=local[chosen]-(local[chosen]@direction)[:,None]*direction
            centre=np.median(lateral,axis=0)
            radius=np.quantile(np.linalg.norm(lateral-centre,axis=1),.70)
            centres.append(f*arm+centre);bones.append(a);radii.append(radius);groups.append(name)
    offsets=np.asarray(centres);bones=np.asarray(bones);radii=np.asarray(radii)
    a=[];b=[]
    for l,x in enumerate(groups):
        for r,y in enumerate(groups[:l]):
            if x==y or set([x,y])=={'torso','head'}:continue
            if x[-1]==y[-1] and {x[:-1],y[:-1]} in ({'arm','hand'},{'leg','shoe'}):continue
            if {x,y} in ({'torso','armL'},{'torso','armR'},{'torso','legL'},{'torso','legR'}):
                if bones[l] in (1,2,16,17) and l%3==0:continue
            a.append(l);b.append(r)
    a,b=np.array(a),np.array(b);cap=radii[a]+radii[b]
    selected=[];pairs=[];original=[];bound=[]
    for i in range(0,len(joints),100):
        sl=slice(i,i+100);c=joints[sl][:,bones]+np.einsum('nfij,fj->nfi',world[sl][:,bones],offsets)
        d=c[:,a]-c[:,b];length=np.linalg.norm(d,axis=-1)
        ii,kk=np.where(length<cap+.085)
        normal=d[ii,kk]/length[ii,kk,None].clip(1e-8)
        selected.extend(i+ii);pairs.extend(np.stack((a[kk],b[kk]),1))
        original.extend(np.einsum('nji,nj->ni',world[i+ii,0],normal))
        bound.extend(np.minimum(cap[kk],length[ii,kk]-.004))
    pts=I(selected);ix=I(np.asarray(pairs));axis=T(np.asarray(original));limit=T(np.asarray(bound))
    bones=I(bones);offsets=T(offsets)
    def loss(pos,rot):
        centre=pos[:,bones]+(rot[:,bones]@offsets[:,:,None])[:,:,:,0]
        n=(rot[pts,0]@axis[:,:,None])[:,:,0]
        signed=((centre[pts,ix[:,0]]-centre[pts,ix[:,1]])*n).sum(1)
        gap=torch.relu(limit-signed)
        worst=gap.new_zeros(len(pos)).scatter_reduce(0,pts,gap,reduce='amax')
        return (gap/.007).square().mean()+.4*(worst/.013).square().mean()
    return loss


def fit(reg,out,path,evidence,version,*,surface_references=(),rail_segments=None,arms=None,stance=None,
        warm_start=None,additional_material=(),traced_ends=None,row_motion=False):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from .programme_source_knees import _match_mass_height
    from .programme_world_motion import evaluate_fk

    def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    def I(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
    def cost(x,sigma):return torch.sqrt(1+(x/sigma).square().sum(-1))-1
    def mean(x,w):return (x*w).sum()/w.sum().clamp_min(1)
    def product(rot,vec):return (rot@vec[...,None])[...,0]
    model=ProgrammeMotion(path);p=model.packet;t=model.times;n=len(t)
    with np.load(evidence) as z:
        if str(z['parameter_sha256'])!=_sha256(path) or str(z['source_sha256'])!=str(p['source_sha256']):
            raise ValueError('Photographic factors belong to another motion')
        np.testing.assert_array_equal(z['pts'],p['pts']);data=dict(z)
    if not np.allclose(np.diff(t),np.diff(t).mean(),atol=1e-9):raise ValueError('Pose derivative requires uniform native exposures')
    q=p['local_quaternion'];local=quat_matrices(q)
    j,R,gear,com=evaluate_fk(p['pelvis_world_m'],local,p,p['mount_local_m'])
    shell=equipment(p)[:,:14]
    mount=T(p['mount_local_m']);shell=T(shell)
    parents=p['parents'][:22];depths=np.zeros(len(parents),int)
    for k in range(1,len(parents)):depths[k]=depths[parents[k]]+1
    levels=[np.flatnonzero(depths==k) for k in range(depths.max()+1)]
    order=np.concatenate(levels);undo=I(np.argsort(order))
    relative=p['rest'][:22]-p['rest'][parents]
    blocks=[(I(children),I(np.searchsorted(levels[k],parents[children])),T(relative[children])) for k,children in enumerate(levels[1:])]
    handj=np.array([25,28,31,34,37,40,43,46,49,52]);handw=np.repeat([20,21],5)
    hand_rest=T(np.einsum('nbji,nbj->nbi',R[:,handw],j[:,handj]-j[:,handw]))
    mass_id=I(p['mass_ids']);mass_off=T(p['mass_offsets']);mass_weight=T(p['mass_fraction'])
    root=T(p['pelvis_world_m']);zcom=T(com[:,2]);xycom=T(com[:,:2])
    xyz0=T(data['xyz']);uv0=T(data['pixel']);J=T(data['jac'])
    oldrot=T(local[:,:22]);j0=T(j[:,:22])
    smooth=gaussian_filter1d(q[:,:22],1.65,axis=0,mode='nearest');smooth/=np.linalg.norm(smooth,axis=2,keepdims=True)
    initial=quat_matrices(smooth)
    if warm_start is not None:
        warm=ProgrammeMotion(warm_start).packet
        np.testing.assert_array_equal(warm['pts'],p['pts'])
        if str(warm.get('photo_motion_evidence_sha256',''))!=_sha256(evidence):
            raise ValueError('Warm pose does not belong to these photographic factors')
        initial=quat_matrices(warm['local_quaternion'][:,:22])
    rel=local[:,:22].swapaxes(-1,-2)@initial
    initial_delta=Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec().reshape(n,22,3)
    gain=np.ones(n)
    if stance is not None and _sha256(stance)!=str(p.get('knee_roles_sha256','')):
        raise ValueError('Rebuilding the supporting leg requires its original photographed role')
    if 'contact_curve_pts' in p and stance is None:
        a,b=p['contact_curve_pts'][[0,-1]]*p['time_base'][0]/p['time_base'][1]
        blend=np.clip(np.maximum(a-t,t-b)/.24,0,1);gain=blend**3*(10-15*blend+6*blend**2)
    G=T(gain[:,None,None]);seed=T(initial_delta);delta=torch.nn.Parameter(torch.zeros_like(seed))
    if row_motion:
        rec,clock,_,camera=calibration(reg)
        np.testing.assert_array_equal(clock,p['pts'])
        if rec['camera']['sha256']!=str(p['camera_sha256']):raise ValueError('Wrong camera readout')
        tau=T(camera.readout_times(np.arange(n)))[:,None,None]
        dt=float(np.mean(np.diff(t)));image_height=int(getattr(camera,'image_height',1080))
    def state():
        extended=torch.cat((delta[:1].expand(2,-1,-1),delta,delta[-1:].expand(2,-1,-1)))
        correction=(extended[:-4]+4*extended[1:-3]+6*extended[2:-2]+4*extended[3:-1]+extended[4:])/16
        loc=oldrot@axis_angle_to_matrix(G*(seed+correction))
        rotations=[loc[:,:1]];positions=[root[:,None]]
        for children,parent,arm in blocks:
            r=rotations[-1][:,parent]
            positions.append(positions[-1][:,parent]+product(r,arm))
            rotations.append(r@loc[:,children])
        rot=torch.cat(rotations,dim=1)[:,undo];pos=torch.cat(positions,dim=1)[:,undo]
        centre=((pos[:,mass_id]+product(rot[:,mass_id],mass_off))*mass_weight[None,:,None]).sum(1)
        dz=zcom-centre[:,2];pos=pos+dz[:,None,None]*vertical
        ankles=rot[:,[7,8],None];points=pos[:,[7,8],None]
        skin=points+product(ankles,shell);shoe=points+product(ankles,mount)
        hand=pos[:,handw]+product(rot[:,handw],hand_rest)
        all_xyz=torch.cat((pos[:,BODY_IDS],hand,skin.flatten(1,2),shoe.flatten(1,2)),1)
        uv=uv0+product(J,all_xyz-xyz0)
        if row_motion:
            velocity=torch.gradient(all_xyz,spacing=dt,dim=0)[0]
            image_velocity=product(J,velocity)
            fraction=(uv[:,:,1:2]/(image_height-1)).clamp(0,1)-.5
            shift=fraction*tau
            shift=torch.cat((shift[:1].clamp_min(0),shift[1:-1],shift[-1:].clamp_max(0)))
            uv=uv+image_velocity*shift
        return loc,pos,skin,shoe,uv,centre,rot
    vertical=T([0,0,1])
    photo=data['photo'];foot=photo[:,17:23].reshape(n,2,3,3)
    body=photo[:,5:17];hmarks=photo[:,[96,100,108,104,92,117,121,129,125,113]]
    def observed(values,base,tolerance):
        conf=np.nan_to_num(values[...,2])
        uv=np.nan_to_num(values[...,:2]);gap=np.linalg.norm(uv-base,axis=-1)
        valid=(conf>1.35)&((uv>[2,2])&(uv<[1918,1078])).all(-1)
        trust=np.clip((conf-1.3)/2.0,0,1)*valid/(1+(gap/tolerance)**4)
        return T(uv),T(trust)
    btarget,bw=observed(body,data['pixel'][:,:12],52.)
    htarget,hw=observed(hmarks,data['pixel'][:,12:22],49.)
    ends=np.stack((foot[:,:,:2].mean(2),foot[:,:,2]),2)
    base=data['pixel'][:,-12:].reshape(n,2,6,2)
    shoe_target,sw=observed(ends,base[:,:,1:3],40.)
    outline=T(data['bounds']);outline_w=T(data['bound_weight']);dirs=T(NORMALS)
    limb_flow=T(data['limb_flow'][1:]);limb_w=T(data['limb_weight'][1:])
    flow=T(data['shoe_flow']);flow_w=T(data['shoe_flow_weight']);lags=data['shoe_lags']
    line=T(data['steel']);lw=T(data['steel_weight'])
    labels=[data['manual_'+k] for k in ('frames','feet','uv','full')]
    if isinstance(additional_material,Path):additional_material=(additional_material,)
    if additional_material:
        extra=material_reads(additional_material,p['pts'],data['shots'],str(p['source_sha256']),base)
        labels=[np.concatenate((a,b)) for a,b in zip(labels,extra)]
    ii=I(labels[0]);ff=I(labels[1]);measured=T(labels[2]);full=T(labels[3])
    g0=T(gear);floor0=g0[:,:,3:,2].amin(2);ground=torch.clamp((.045-floor0)/.033,0,1)
    old_shell=xyz0[:,22:50].reshape(n,2,14,3);skin0=old_shell[:,:,:,2].amin(2)
    low_skin=torch.clamp((.022-skin0)/.017,0,1)
    opening=np.zeros(n,bool);both=np.zeros(n,bool)
    if 'stationary_knee_reads_sha256' in p:
        with (path.with_suffix('')/'stationary_knee_review.json').open(encoding='utf8') as handle:contact=json.load(handle)
        if contact['reads_sha256']!=str(p['stationary_knee_reads_sha256']) or contact['parameter_sha256']!=_sha256(path):
            raise ValueError('Opening support review belongs to another source or motion')
        a,b=contact['paired_source_s'];both=(t>=a)&(t<=b)
        opening=(t>=a)&(t<=contact['right_source_s'][1])
    stationary=T(opening[:,None]);pair=T(both[:,None]);knee0=j0[:,[4,5]]
    stationary_z=torch.clamp((.14-knee0[:,:,2])/.06,0,1)
    skin_loss=part_loss=None
    if surface_references:
        skin_loss=_skin_barrier(p,local,j,R,surface_references,T,I)
        part_loss=_part_guard(p,j,R,T,I)
        owner=np.r_[[15]*3,[20]*15,[21]*15]
        rest_extra=T(np.einsum('nbji,nbj->nbi',R[:,owner],j[:,22:]-j[:,owner]))
        rot_extra=T(R[:,owner].swapaxes(-1,-2)@R[:,22:]);local_extra=T(local[:,22:])
    if rail_segments:
        with np.load(rail_segments) as z:
            np.testing.assert_array_equal(z['pts'],p['pts'])
            if str(z['source_sha256'])!=str(p['source_sha256']):raise ValueError('Wrong steel fragment source')
            strips=T(z['line']);stripe_weight=T(z['quality'])
            segment=strips[:,:,1]-strips[:,:,0]
            stripe_normal=torch.stack((-segment[:,:,1],segment[:,:,0]),2)/segment.norm(dim=-1,keepdim=True).clamp_min(1)
            stripe_axis=segment/segment.norm(dim=-1,keepdim=True).clamp_min(1)
            extent=T(z['extent']) if 'extent' in z else None
    if arms:
        doc=json.loads(arms.read_text(encoding='utf8'))
        if doc['source_sha256']!=str(p['source_sha256']):raise ValueError('Wrong wrist readings')
        observations=[r for win in doc['windows'] for r in win['observations'] if r['role']=='fit']
        armi=I(np.searchsorted(p['pts'],[r['pts'] for r in observations]))
        armb=I([np.flatnonzero(BODY_IDS==r['joint'])[0] for r in observations])
        armt=T([r['uv'] for r in observations])
    if traced_ends is not None:
        with np.load(traced_ends) as z:
            np.testing.assert_array_equal(z['pts'],p['pts'])
            expected=set(data['reads_sha256'].tolist())|{_sha256(f) for f in additional_material}
            if (str(z['source_sha256'])!=str(p['source_sha256']) or
                    set(z['reads_sha256'].tolist())!=expected or str(z['mask_sha256'])!=str(data['mask_sha256'])):
                raise ValueError('Traced steel must use these original readings and shoe silhouettes')
            ei,ef=np.where(z['weight']>.20);traced=T(z['ends'][ei,ef]);tw=T(z['weight'][ei,ef])
            ei=I(ei);ef=I(ef)
    epochs=720 if warm_start is not None else 270
    opt=torch.optim.Adam([delta],lr=.0045 if warm_start is not None else .012)
    for epoch in range(epochs):
        loc,pos,skin,shoe,uv,centre,rot=state();boot_uv=uv[:,-12:].reshape(n,2,6,2)
        shell_uv=uv[:,22:50].reshape(n,2,14,2);rail=boot_uv[:,:,3:]
        photo_loss=mean(cost(uv[:,:12]-btarget,8.),bw)+.45*mean(cost(uv[:,12:22]-htarget,7.),hw)
        photo_loss+=.58*mean(cost(boot_uv[:,:,1:3]-shoe_target,8.),sw)
        # The white leather and the steel are distinct materials. A segmentation
        # may include the runner or end at the sole; either boundary is admissible.
        leather=(shell_uv@dirs.T).amax(2);outer=torch.maximum(leather,(rail@dirs.T).amax(2))
        miss=torch.relu(leather-outline)-torch.relu(outline-outer)
        outline_loss=mean(torch.sqrt(1+(miss/4.5).square()).mean(2)-1,outline_w)
        axis=rail[:,:,2]-rail[:,:,0];norm=torch.stack((-axis[:,:,1],axis[:,:,0]),-1)/axis.norm(dim=-1,keepdim=True).clamp_min(2)
        line_error=((line-rail[:,:,1,None])*norm[:,:,None]).sum(-1)
        line_loss=mean((torch.sqrt(1+(line_error/3.5).square())-1).mean(2),lw)
        ends=rail[ii,ff][:,[0,2]]
        distance=torch.minimum(cost(ends-measured,3.5).mean(1),cost(ends-measured.flip(1),3.5).mean(1))
        fragment=((measured-rail[ii,ff,1,None])*norm[ii,ff,None]).sum(-1)
        manual_loss=(full*distance+(1-full)*(torch.sqrt(1+(fragment/3.5).square())-1).mean(1)).mean()
        optical=mean(cost(uv[1:,:12]-uv[:-1,:12]-limb_flow,3.),limb_w)
        for k,lag in enumerate(lags):
            optical+=.60*mean(cost(boot_uv[lag:]-boot_uv[:-lag]-flow[lag:,k],2.7+lag*.3),flow_w[lag:,k])
        rel=loc[:-1].transpose(-1,-2)@loc[1:]
        accel=(rel[1:]-rel[:-1]).square().sum((-1,-2))
        angular=(accel/(2*.037**2)).mean()+.08*(accel.amax(1)/(2*.062**2)).mean()
        bend=loc[:,[4,5]]
        hinge=(torch.relu(.986-bend[:,:,0,0])/.065).square().mean()
        knee_angle=torch.atan2(bend[:,:,2,1],bend[:,:,1,1])
        hinge+=(torch.relu(-.055-knee_angle)/.085).square().mean()
        travel=(pos-j0).square().sum(-1)
        pose_prior=.3*(travel/.049**2).mean()+.21*(delta/.18).square().mean()
        pose_prior+=.33*(torch.diff(pos-root[:,None],n=2,dim=0)/.007).square().mean()
        ice=(ground*((shoe[:,:,3:,2].amin(2)-floor0)/.0015).square()).mean()
        ice+=(low_skin*((skin[:,:,:,2].amin(2)-skin0)/.0025).square()).mean()
        ice+=(torch.relu(-.001-skin[:,:,:,2].amin(2))/.002).square().mean()
        ice+=(torch.relu(-.001-shoe[:,:,3:,2].amin(2))/.002).square().mean()
        ice+=.8*mean(((pos[:,[4,5],2]-knee0[:,:,2])/.003).square(),stationary_z)
        knee_shift=pos[:,[4,5],:2]-knee0[:,:,:2]
        ice+=mean((knee_shift.mean(1)/.012).square().sum(1),pair[:,0])
        ice+=.65*mean((knee_shift[:,1]/.018).square().sum(1),stationary[:,0])
        loss=1.45*photo_loss+2.8*outline_loss+1.5*line_loss+2.2*manual_loss+1.35*optical+1.4*angular+ice+pose_prior+.6*hinge
        loss+=.52*((centre[:,:2]-xycom)/.013).square().mean()
        if surface_references:
            ext_pos=pos[:,owner]+product(rot[:,owner],rest_extra)
            ext_rot=rot[:,owner]@rot_extra
            mesh_cost=skin_loss(torch.cat((pos,ext_pos),1),torch.cat((rot,ext_rot),1),torch.cat((loc,local_extra),1))
            rod_cost=part_loss(pos,rot)
            loss+=mesh_cost+rod_cost
            shoe_low=shoe[:,:,3:,2].amin(2);skin_low=skin[:,:,:,2].amin(2)
            breach=torch.relu(torch.maximum(-shoe_low,-skin_low)-.001)
            loss+=.35*(torch.topk(breach.flatten(),max(8,n//60)).values/.0025).square().mean()
            loss+=mean(((shoe_low[ii,ff]-floor0[ii,ff])/.0018).square(),ground[ii,ff])
        if rail_segments:
            offset=((rail[:,:,1,None]-strips)*norm[:,:,None]).sum(-1)
            # The angles of actual visible edge fragments also restrain false
            # pitch when a boot points obliquely at the broadcast camera.
            ang=((axis*stripe_normal).sum(-1)).abs()
            loss+=.65*mean((torch.sqrt(1+(offset/3.8).square())-1).mean(2),stripe_weight)
            loss+=.25*mean(torch.sqrt(1+(ang/8.).square())-1,stripe_weight)
            if extent is not None:
                # A visible edge must fit inside the projected runner. Where
                # the outline supports its ends, retain an uncertainty band
                # for the different rear overhangs of the steel and leather.
                film=((extent-strips.mean(2,keepdim=True))*stripe_axis[:,:,None]).sum(-1)
                actual=(strips[:,:,1]-strips[:,:,0]).norm(dim=2)
                span=film[:,:,1]-film[:,:,0]
                pred=((rail[:,:,[0,2]]-strips.mean(2,keepdim=True))*stripe_axis[:,:,None]).sum(-1)
                low=pred.amin(2);high=pred.amax(2)
                tol=2.5+.075*span
                near=torch.stack((torch.relu(low-film[:,:,0]-tol),torch.relu(film[:,:,1]-high-tol),
                                  torch.relu(low+.48*actual-2),torch.relu(.48*actual-high-2)),dim=2)
                loss+=2.1*mean(cost(near,4.5),stripe_weight)
                loss+=.82*mean((torch.sqrt(1+(offset/4.5).square())-1).mean(2),stripe_weight)
        if arms:loss+=1.10*cost(uv[armi,armb]-armt,4.5).mean()
        if traced_ends is not None:
            predicted=rail[ei,ef][:,[0,2]]
            a=cost(predicted-traced,5).mean(1);b=cost(predicted-traced.flip(1),5).mean(1)
            loss+=1.2*mean(torch.minimum(a,b),tw)
        opt.zero_grad();loss.backward();opt.step()
        if epoch in [round(epochs*fraction) for fraction in (.39,.66,.84,.94)]:opt.param_groups[0]['lr']*=.55
        if epoch%80==0 or epoch==epochs-1:
            log(out,'photo_motion_iterate',version=version,iteration=epoch,frames=n,device='cuda',loss=float(loss.detach()),
                photo=float(photo_loss.detach()),outline=float(outline_loss.detach()),steel=float(line_loss.detach()),
                temporal=float(angular.detach()),contact=float(ice.detach()),source_uv_motion=float(optical.detach()),
                skin=float(mesh_cost.detach()) if surface_references else None,
                part=float(rod_cost.detach()) if surface_references else None,manual=float(manual_loss.detach()))
    if not torch.isfinite(loss):raise ValueError('Nonfinite whole-programme photographic refinement')
    with torch.no_grad():rot=state()[0].cpu().numpy().astype(float)
    changed=gain>0
    local[changed,:22]=rot[changed]
    packet=dict(p,local_quaternion=make_quat(local),pelvis_world_m=p['pelvis_world_m'].copy())
    if stance is not None:
        packet={k:v for k,v in packet.items() if not k.startswith('contact_curve_')}
        packet['previous_contact_curve_parent_sha256']=_sha256(path)
    _match_mass_height(model,packet,changed)
    dest=path.parent/(version+'.npz')
    if rail_segments:packet['photo_rail_segments_sha256']=_sha256(rail_segments)
    if arms:packet['photo_named_arms_sha256']=_sha256(arms)
    if additional_material:
        packet['photo_extra_material_sha256']=_sha256(additional_material[0])
        packet['photo_extra_material_series_sha256']=[_sha256(f) for f in additional_material]
    if traced_ends is not None:packet['photo_traced_ends_sha256']=_sha256(traced_ends)
    if row_motion:packet['photo_shutter_camera_sha256']=p['camera_sha256']
    if warm_start is not None:packet['photo_warm_start_sha256']=_sha256(warm_start)
    write_packet(dest,**dict(packet,photo_motion_parent_sha256=_sha256(path),photo_motion_evidence_sha256=_sha256(evidence)))
    with np.load(path.parent/(path.stem+'_phase.npz')) as phase:
        write_packet(dest.parent/(version+'_phase.npz'),**dict(phase))
    log(out,'source_clock_photographic_pose',version=version,path=str(dest),sha256=_sha256(dest),frames=n)
    return dest


def review(reg,path,evidence,reading_files):
    from .programme_world_review import distribution
    rec,pts,names,cam=calibration(reg)
    m=ProgrammeMotion(path);p=m.packet;scale=cam.info['metres_per_scene_unit']
    if str(p['camera_sha256'])!=rec['camera']['sha256'] or str(p['source_sha256'])!=rec['source']['sha256']:
        raise ValueError('Different camera or original movie in photographic review')
    with np.load(evidence) as archive:
        np.testing.assert_array_equal(archive['pts'],pts)
        if str(archive['source_sha256'])!=str(p['source_sha256']):raise ValueError('Different source for image residuals')
        if 'photo_motion_evidence_sha256' in p and _sha256(evidence)!=str(p['photo_motion_evidence_sha256']):
            raise ValueError('Photo evidence differs from fitted support')
        data=dict(archive)
    shell=equipment(p)[:,:14];values=[]
    from .rebuild_exposure_body import moving_projection
    for k in range(0,len(pts),160):
        ix=np.arange(k,min(len(pts),k+160))
        tau=cam.readout_times(ix)
        nodes=np.stack([source_points(m(np.clip(m.times[ix]+fraction*tau,m.times[0],m.times[-1])),shell)/scale
                        for fraction in (-.5,0,.5)],axis=1)
        values.append(moving_projection(cam,nodes,ix)['uv'])
    pixel=np.concatenate(values);n=len(pts)
    shoe=pixel[:,-12:].reshape(n,2,6,2);leather=(pixel[:,22:50].reshape(n,2,14,2)@NORMALS.T).max(2)
    outer=np.maximum(leather,(shoe[:,:,3:]@NORMALS.T).max(2));observed=data['bounds']
    outline=np.maximum(leather-observed,0)+np.maximum(observed-outer,0)
    axis=shoe[:,:,5]-shoe[:,:,3];normal=np.stack((-axis[:,:,1],axis[:,:,0]),2)
    normal/=np.linalg.norm(normal,axis=2,keepdims=True).clip(2)
    steel=abs(((data['steel']-shoe[:,:,4,None])*normal[:,:,None]).sum(-1)).mean(2)
    boot_flow=np.linalg.norm(shoe[1:]-shoe[:-1]-data['shoe_flow'][1:,0],axis=-1)
    limb_flow=np.linalg.norm(pixel[1:,:12]-pixel[:-1,:12]-data['limb_flow'][1:],axis=-1)
    rot=quat_matrices(p['local_quaternion'][:,:22]);step=rot[:-1].swapaxes(-1,-2)@rot[1:]
    angular=np.rad2deg(Rotation.from_matrix(step.reshape(-1,3,3)).as_rotvec().reshape(n-1,22,3))
    change=np.linalg.norm(np.diff(angular,axis=0),axis=2)
    t=m.times;rows={};named=[];documents={}
    for file in reading_files:
        doc=json.loads(file.read_text(encoding='utf8'))
        if doc['source_sha256']!=rec['source']['sha256']:raise ValueError('Different source for manual check')
        documents[file.name]=_sha256(file)
        for row in doc.get('samples',[]):
            if 'ends_uv' not in row:continue
            i=np.searchsorted(pts,row['pts']);side=('left','right').index(row['foot'])
            if i>=len(pts) or pts[i]!=row['pts'] or row.get('shot',cam.shot_ids[i])!=cam.shot_ids[i]:
                raise ValueError('Native steel measurement has the wrong exposure or shot')
            actual=np.asarray(row['ends_uv']);pred=shoe[i,side,[3,5]]
            err=min(np.linalg.norm(pred-q,axis=1).mean() for q in (actual,actual[::-1]))
            named.append(dict(pts=row['pts'],source_s=t[i],shot=str(cam.shot_ids[i]),foot=row['foot'],role=row['role'],
                              file=file.name,error_px=float(err),centroid_error_px=float(np.linalg.norm(pred.mean(0)-actual.mean(0))),
                              length_error_px=float(np.linalg.norm(pred[0]-pred[1])-np.linalg.norm(actual[0]-actual[1]))))
    for shot in ['whole',*names]:
        on=np.ones(n,bool) if shot=='whole' else cam.shot_ids==shot
        edges=on[1:]&on[:-1];triples=edges[1:]&edges[:-1]
        ore=outline.mean(2)[on[:,None]&(data['bound_weight']>.30)]
        curve=steel[on[:,None]&(data['steel_weight']>.25)]
        ar=change[triples].max(1)
        rows[str(shot)]=dict(outline_direction_mean_px=distribution(ore),steel_fragment_normal_px=distribution(curve),
            boot_flow_error_px=distribution(boot_flow[edges[:,None,None]&(data['shoe_flow_weight'][1:,0]>.30)]),
            limb_flow_error_px=distribution(limb_flow[edges[:,None]&(data['limb_weight'][1:]>.30)]),
            maximum_joint_velocity_change_deg_per_exposure=distribution(ar),
            exposures_over_20deg_velocity_change=int((ar>20).sum()),exposures_over_40deg_velocity_change=int((ar>40).sum()),
            highest_local_rotation_step_deg=float(np.linalg.norm(angular[edges],axis=2).max()))
    tail=[]
    for ids in ([0,3,6,9,12,15],[1,2,4,5,7,8],[13,14,16,17,18,19,20,21]):
        a=change[:,ids];i,k=np.unravel_index(a.argmax(),a.shape)
        tail.append(dict(joints=ids,maximum_joint=ids[k],source_s=t[i+1],degrees_per_exposure=float(a[i,k])))
    report=dict(parameter_sha256=_sha256(path),source_sha256=str(p['source_sha256']),evidence=str(evidence),
                evidence_sha256=_sha256(evidence),read_files_sha256=documents,projection='moving_body_original_row_time',
                sections=rows,rotation_tails=tail,named_edge_errors=named,
                endpoint_px_by_file={f:{role:distribution([r['error_px'] for r in named if r['file']==f and r['role']==role])
                    for role in sorted({r['role'] for r in named if r['file']==f})} for f in documents},
                held_endpoint_px=distribution([row['error_px'] for row in named if row['role']=='check']),
                role_scope='Roles are from the original reading files. A check reused for diagnosis, '
                           'model selection or subsequent ice-plane placement is a development reading.')
    (path.with_suffix('')/'photographic_motion_review.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report
