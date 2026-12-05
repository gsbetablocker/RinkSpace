"""Fit the articulated legs to the ice and to moving footwear on the original film clock."""
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_held_pose import ease
from .programme_mass_height import synchronize_native_root
from .programme_photo_motion import NORMALS
from .programme_seed import log,write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,evaluate_fk,quat_matrices
from .programme_world_player import equipment


def fit(reg,out,path,reference,evidence,stances,actions,dest,*,config,step_pass=False,iterations=None):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix,matrix_to_axis_angle
    m=ProgrammeMotion(path);ref=ProgrammeMotion(reference);p=m.packet;t=m.times;n=len(t)
    rec,pts,shots,cam=calibration(reg);idx=np.arange(n);scale=cam.info['metres_per_scene_unit']
    def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    def mv(a,b):return (a@b[...,None])[...,0]
    def robust(d,width):return (1+(d/width).square().sum(-1)).sqrt()-1
    def read(file):return json.loads(file.read_text(encoding='utf8'))
    a=read(actions)
    if config['source_sha256']!=rec['source']['sha256']:raise ValueError('Stance settings and film differ')
    with np.load(stances) as s,np.load(evidence) as e:
        for table in (s,e):
            np.testing.assert_array_equal(table['pts'],pts)
            if str(table['source_sha256'])!=rec['source']['sha256']:raise ValueError('Film mismatch')
        if s['action_sha256']!=_sha256(actions):raise ValueError('Stance labels changed')
        weight=s['weight'];scope=s['scope'];side=s['side'];named=s['named']
        flow=T(e['shoe_flow'][:,0,:,[3,5]].transpose(1,2,0,3));fw=T(e['shoe_flow_weight'][:,0,:,[3,5]].transpose(1,2,0))
        bounds=e['bounds'];bw=e['bound_weight'];lines=e['steel'];lw=e['steel_weight']
        photo=e['photo'][:,[13,14]]
    cut=cam.shot_ids[1:]!=cam.shot_ids[:-1]
    root=p['pelvis_world_m'];local=quat_matrices(p['local_quaternion'])
    j,r,g,com=evaluate_fk(root,local,p,p['mount_local_m'])
    base=T(local[:,[1,2,4,5,7,8]].reshape(n,3,2,3,3));ref_q=quat_matrices(ref.packet['local_quaternion'])
    jr,rr,gr,_=evaluate_fk(ref.packet['pelvis_world_m'],ref_q,ref.packet,p['mount_local_m'])
    skin=equipment(p)[:,:14];mount=p['mount_local_m']
    def points(j,r,g):
        leather=j[:,[7,8],None]+np.einsum('nsij,skj->nski',r[:,[7,8]],skin)
        return np.concatenate((g.reshape(n,12,3),leather.reshape(n,28,3),j[:,[4,5]]),1)
    xyz=points(j,r,g);old=points(jr,rr,gr)
    uv,jac=cam.with_jacobian(xyz/scale,idx);old_uv=cam.project(old/scale,idx)
    # Use the exposure-dependent readout offset already measured for the seed.
    raw=[]
    for shot in shots:
        with np.load(reference.with_suffix('')/(shot+'.npz')) as z:
            if str(z['parameter_sha256'])!=_sha256(reference):raise ValueError('Stale source replay')
            raw.extend(z['skate6_uv'])
    measured=np.asarray(raw).reshape(n,12,2);offset=measured-old_uv[:,:12]
    uv[:,:12]+=offset;old_uv[:,:12]=measured
    J=T(jac/scale);uv0=T(uv);prior_px=T(old_uv)
    h=g[:,:,3:,2].min(2);h0=gr[:,:,3:,2].min(2)
    # Preserve the duration and height of a real free-leg swing. The low-amplitude
    # filter acts on sub-100-ms reversals only, with less damping when visible flow agrees.
    smooth_h=h0.copy()
    for shot in shots:
        ii=np.where(cam.shot_ids==shot)[0]
        smooth_h[ii]=gaussian_filter1d(h0[ii],1.65,axis=0,mode='nearest')
    sz=np.maximum(smooth_h,.0008)
    activity=(np.maximum(abs(h-.0008)*weight,abs(h0-smooth_h)*(1-weight))/.013).max(1)
    strength=ease(np.clip(gaussian_filter1d(maximum_filter1d(activity,11),2),0,1))*scope
    if step_pass:strength=np.maximum(strength,.9*scope)
    gain=T(strength[:,None,None,None])
    stance=T(weight);free=T(1-weight);target=T(sz)
    zz=T(root[:,2,None]);g0=T(g-root[:,None,None]);xyz0=T(xyz-root[:,None])
    L=T(local);origin=T(j-root[:,None]);rot=T(r);off=T(p['mass_offsets']);frac=T(p['mass_fraction'])
    rest=T(p['rest']);mount_t=T(mount);skin_t=T(skin)
    states=[1,2,4,5,7,8,10,11]
    def evaluate(delta):
        change=axis_angle_to_matrix(gain*delta)
        loc=base@change
        pos={};rotations={}
        for bone in states:
            parent=p['parents'][bone];par_r=rotations.get(parent,rot[:,parent])
            pos[bone]=pos.get(parent,origin[:,parent])+mv(par_r,rest[bone]-rest[parent])
            k=states.index(bone)
            rotations[bone]=par_r@(loc[:,k//2,k%2] if k<6 else L[:,bone])
        dc=0.
        for k,bone in enumerate(p['mass_ids']):
            if bone in pos:
                dc=dc+frac[k]*(pos[bone]-origin[:,bone]+mv(rotations[bone]-rot[:,bone],off[k]))
        ankle=torch.stack([pos[7],pos[8]],1)-dc[:,None];ar=torch.stack([rotations[7],rotations[8]],1)
        gear=ankle[:,:,None]+mv(ar[:,:,None],mount_t);shell=ankle[:,:,None]+mv(ar[:,:,None],skin_t)
        knees=torch.stack([pos[4],pos[5]],1)-dc[:,None]
        cloud=torch.cat([gear.flatten(1,2),shell.flatten(1,2),knees],1);px=uv0+mv(J,cloud-xyz0)
        return loc,gear,shell,px
    # Projected silhouette observations are safe only on well-separated shoes.
    old_gear=old_uv[:,:12].reshape(n,2,6,2);old_shell=old_uv[:,12:40].reshape(n,2,14,2)
    span=np.ptp(old_shell,axis=2).max(2).clip(10)
    sep=np.linalg.norm(old_shell[:,1].mean(1)-old_shell[:,0].mean(1),axis=1)
    confident=np.clip((sep[:,None]/span-.74)/.62,0,1)
    odir=old_gear[:,:,5]-old_gear[:,:,3];length=np.linalg.norm(odir,axis=2).clip(1)
    odir/=length[:,:,None];direction=lines[:,:,-1]-lines[:,:,0]
    direction/=np.linalg.norm(direction,axis=2).clip(1)[:,:,None]
    direction*=np.where((direction*odir).sum(2)<0,-1,1)[:,:,None]
    normal=T(np.stack((-direction[:,:,1],direction[:,:,0]),axis=-1))
    ends=old_gear[:,:,[3,5]]
    oldline=((ends-lines.mean(2)[:,:,None])*normal.cpu().numpy()[:,:,None]).sum(-1)
    line_weight=T(lw*confident*(np.abs(oldline).max(2)<16)*(length>8))
    observed_line=np.zeros((n,2,2));observed_normal=np.zeros_like(observed_line);line_gain=np.zeros((n,2))
    if step_pass:
        film_source=read(reg.parent/config['fragment_file'])
        if film_source['source_sha256']!=rec['source']['sha256']:raise ValueError('Step fragments belong to a different film')
        for row in film_source['samples']:
            i=np.searchsorted(pts,row['pts']);s=int(row['foot']=='right')
            pts2=np.asarray(row['segment_uv']);axis=pts2[1]-pts2[0];normal_xy=np.array([-axis[1],axis[0]])/np.linalg.norm(axis)
            original=old_gear[i,s,[3,5]]
            # A cropped runner supplies its supporting line; its two ends can extend out of the crop.
            if np.dot(original[1]-original[0],axis)<0:normal_xy=-normal_xy
            correction=((pts2.mean(0)-original.mean(0))*normal_xy).sum()
            for j in range(max(0,i-7),min(n,i+8)):
                if cam.shot_ids[j]!=cam.shot_ids[i]:continue
                w=(1-abs(j-i)/8)**2
                fresh=old_gear[j,s,[3,5]];direction_j=fresh[1]-fresh[0]
                base_normal=np.array([-direction_j[1],direction_j[0]])/max(1.,np.linalg.norm(direction_j))
                src_normal=normal_xy if j==i else base_normal
                midpoint=pts2.mean(0) if j==i else fresh.mean(0)+correction*base_normal
                if w>line_gain[j,s]:
                    observed_line[j,s]=midpoint;observed_normal[j,s]=src_normal;line_gain[j,s]=w
    marked,marked_n,marked_w=map(T,(observed_line,observed_normal,line_gain))

    line_c=T(lines.mean(2));axes=T(NORMALS[::2].T);observed=T(bounds[:,:,::2])
    dif=(old_shell@NORMALS.T).max(2)-bounds
    mask_w=T(bw*confident*(np.abs(dif).mean(2)<15))
    same=T((~cut).astype(float))[:,None,None]
    orig_diff=old_gear[1:,:,[3,5]]-old_gear[:-1,:,[3,5]]
    bwflow=fw[1:]*same*(torch.linalg.norm(flow[1:]-T(orig_diff),dim=-1)<32)
    dirs=gr[:,:,5]-gr[:,:,3];slope=dirs[:,:,2]/np.linalg.norm(dirs,axis=-1).clip(.01)
    # Long single-support glides show the steel nearly lengthwise on the ice;
    # leave pick-assisted takeoffs, crossed steps and turns free to rock.
    flat=np.zeros((n,2))
    if step_pass:
        for row in a['actions']:
            if row['action'] in config['flat_runner_glides']:
                lo,hi=row['source_s'];s=int(row['stance']=='right')
                flat[:,s]=ease((t-lo+.06)/.12)*ease((hi+.06-t)/.12)+flat[:,s]
    glide=T(np.maximum(flat[1:],flat[:-1]))
    flat=T(flat)
    root_world=T(root[:,None,None])
    diff_mask=T((~(cut[1:]|cut[:-1])).astype(float))[:,None,None]
    knee_obs=T(photo[:,:,:2]);kw=T(photo[:,:,2]*((np.linalg.norm(photo[:,:,:2]-old_uv[:,-2:],axis=2))<21))
    delta=torch.nn.Parameter(torch.zeros((n,3,2,3),device='cuda'));opt=torch.optim.Adam([delta],lr=.010)
    count=iterations or (270 if step_pass else 340)
    for it in range(count):
        loc,gear,shell,px=evaluate(delta);steel_z=gear[:,:,3:,2].amin(2)+zz
        shell_z=shell[:,:,:,2].amin(2)+zz
        rail=px[:,:12].reshape(n,2,6,2)[:,:,[3,5]]
        ice=stance*(steel_z-.0008)
        breach=torch.relu(-.0005-torch.minimum(steel_z,shell_z))
        ground=(ice/.0021).square().mean()+.075*(ice.abs().flatten().topk(100).values/.003).square().mean()
        floor=.85*(breach/.0018).square().mean()+.10*(breach.flatten().topk(100).values/.0018).square().mean()
        free_height=.46*((free*(steel_z-target))/.024).square().mean()
        pixel=robust(px[:,:12]-prior_px[:,:12],5).mean()+.45*robust(px[:,-2:]-prior_px[:,-2:],5).mean()
        angular=matrix_to_axis_angle(loc[:-1].transpose(-1,-2)@loc[1:])
        accel=(angular[1:]-angular[:-1]).norm(dim=-1)*diff_mask
        temporal=.82*(accel/.058).square().mean()+1.8*(torch.relu(accel-.14).flatten().topk(40).values/.018).square().mean()
        travel=gear-g0
        regular=.29*(delta/.21).square().mean()+.21*((travel[1:]-travel[:-1])/.014).square().mean()
        if step_pass:
            along=((rail-line_c[:,:,None])*normal[:,:,None]).sum(-1)
            film=1.8*(robust(along,3.2)*line_weight).mean()
            hull=(px[:,12:40].reshape(n,2,14,2)@axes).amax(2)
            outer=torch.maximum(hull,(rail@axes).amax(2))
            outside=torch.relu(hull-observed)+torch.relu(observed-outer)
            film+=.70*((torch.sqrt(1+(outside/3.5).square())-1)*mask_w[:,:,None]).mean()
            film+=2.2*(robust(rail[1:]-rail[:-1]-flow[1:],2.4)*bwflow).mean()
            film+=.50*(robust(px[:,-2:]-knee_obs,5.)*kw).mean()
            pitch=(gear[:,:,5,2]-gear[:,:,3,2]).abs()
            separation=((rail-marked[:,:,None])*marked_n[:,:,None]).sum(-1)
            film+=24.*(robust(separation,2.5)*marked_w).mean()
            film+=.62*((torch.relu(pitch-.014)*flat)/.012).square().mean()
            # Differentiate the same body-fixed steel samples across both frames.
            # Switching the spatial minimum would count rocking along the blade as slip.
            world_steel=gear[:,:,3:]+root_world
            z_mid=.5*(world_steel[1:,:,:,2]+world_steel[:-1,:,:,2])
            contact=torch.softmax(-(z_mid-z_mid.amin(2,keepdim=True))/.003,dim=2)
            velocity=((world_steel[1:,:,:,:2]-world_steel[:-1,:,:,:2])*contact[:,:,:,None]).sum(2)/float(np.median(np.diff(t)))
            tangent=(world_steel[1:,:,2,:2]-world_steel[1:,:,0,:2]+world_steel[:-1,:,2,:2]-world_steel[:-1,:,0,:2])
            tangent=tangent/tangent.norm(dim=-1,keepdim=True).clamp_min(.015)
            slide=velocity[:,:,0]*tangent[:,:,1]-velocity[:,:,1]*tangent[:,:,0]
            film+=.70*((torch.sqrt(1+(slide/.45).square())-1)*glide).mean()

        else:film=0.
        loss=ground+floor+free_height+1.6*pixel+temporal+regular+film
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if it in (int(count*.59),int(count*.84)):
            for group in opt.param_groups:group['lr']*=.42
    with torch.no_grad():final=evaluate(delta)[0].cpu().numpy()
    q=p['local_quaternion'].copy();nodes=states[:6];changed=strength>1e-8;rows=np.flatnonzero(changed)
    edits=Rotation.from_matrix(final[changed].reshape(-1,3,3)).as_quat().reshape(-1,6,4)
    q[np.ix_(rows,nodes)]=edits*np.where((q[np.ix_(rows,nodes)]*edits).sum(2)<0,-1,1)[:,:,None]
    p['local_quaternion']=q;synchronize_native_root(p);p['stance_series_sha256']=_sha256(stances)
    p['step_action_source_sha256']=_sha256(actions)
    write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as ph:
        write_packet(dest.with_name(dest.stem+'_phase.npz'),**dict(ph))
    log(out,'action_stance_source_fit' if step_pass else 'full_programme_bilateral_runner_fit',path=str(dest),parent=_sha256(path),changed_frames=len(rows),source=rec['source']['sha256'],iterations=count)

