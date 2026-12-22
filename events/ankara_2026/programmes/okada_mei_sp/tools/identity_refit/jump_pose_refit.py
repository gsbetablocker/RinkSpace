"""Four local SMPL-X and skate pose refinements on the source exposure clock."""
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import cv2
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from runner_image_review import WORK, PROGRAM, digest, write
from fit_transitions import prepared
from query_single_motion import ProgrammeMotion
from visual_body_controls import Projection, rotate, robust
from joint_source_objective import LANDMARK, tensor as T, matrix, qexp

BASE=WORK/'skater_replay'
OUT=WORK/'jump_refit'
READINGS=PROGRAM/'jump_blades_1120'
WINDOWS=[('3F',47.72,49.14,48.20,48.76),('3T',49.16,50.54,49.55,50.09),
         ('2A',77.28,78.64,77.70,78.17),('3Lz',116.74,118.18,117.19,117.77)]


def log(action,**fields):
    line=json.dumps(dict(action=action,**fields),ensure_ascii=False)
    with (OUT/'fit.jsonl').open('a',encoding='utf8') as file:
        file.write(line+'\n')
    print(line,flush=True)


def compact_leg_frames(packet,full):
    joints=np.array([0,1,2,4,5,7,8])
    keep=np.isin(full['axial_bone_chains'],joints).all(axis=1)
    packet.update(axial_bone_chains=np.searchsorted(joints,full['axial_bone_chains'][keep]),
                  axial_bone_axes=full['axial_bone_axes'][keep],
                  axial_bone_angle_controls=full['axial_bone_angle_controls'][:,keep],
                  chart=full['absolute_rotation_edge_reference_quaternion'][:,joints],
                  review_windows_s=np.array([w[1:3] for w in WINDOWS]))


def save_contact_events(folder):
    with np.load(BASE/'modes.npz') as source:
        modes=dict(source)
    evidence=BASE/'jump_dynamics/jump_dynamics.json'
    readings=json.loads(evidence.read_text('utf8'))['jumps']
    t=modes['pts']/12800.
    rows=[]
    for name,a,b,off,on in WINDOWS:
        raw=readings[name]
        np.testing.assert_allclose(raw['working_seconds'],[off,on])
        air=np.flatnonzero((t>=a)&(t<=b)&(modes['decision']==0))
        begin=min(t[air[0]],off-.01);end=max(t[air[-1]]+.02,on)+.02
        last,first=[{'left':1,'right':2}[raw[k]] for k in ('last_support_foot','first_landing_foot')]
        modes['decision'][(t>=begin)&(t<off)]=last
        modes['decision'][(t>=off)&(t<on)]=0
        modes['decision'][(t>=on)&(t<end)]=first
        rows.append([begin,off,on,end,last,first])
    modes.update(jump_source_events=rows,jump_event_source_sha256=digest(evidence))
    tmp=folder/'modes.pending.npz'
    np.savez_compressed(tmp,**modes);tmp.replace(folder/'modes.npz')


def finish_continuous_pose(source=None,folder=None):
    """Interpolate the fitted anatomical frames themselves on the exposure clock."""
    source=source or WORK/'jump_motion';folder=folder or WORK/'jump_delivery'
    folder.mkdir(exist_ok=True)
    m=ProgrammeMotion(source);parent=ProgrammeMotion(BASE)
    quats=[];slopes=[];positions=[]
    with np.load(source/'candidate.npz') as z:
        times=z['csk_jump_seconds'];offsets=z['csk_jump_offsets']
        root_delta=z['csk_jump_position_m']
    h=.00005
    for a,b in zip(offsets[:-1],offsets[1:]):
        t=times[a:b]
        s=m.ref.at(t);before=parent.ref.at(t)
        def full(state):
            return np.concatenate([state['Q'][:,None],state['local_R']],1)
        old=full(before);new=full(s)
        # Match the entering and leaving velocities on the uninterrupted glide.
        u=np.minimum(t-t[0],t[-1]-t)/.14
        u=np.clip(u,0,1);u=u**3*(10-15*u+6*u*u)
        change=Rotation.from_matrix((old.swapaxes(-1,-2)@new).reshape(-1,3,3)).as_rotvec().reshape(len(t),22,3)
        new=old@Rotation.from_rotvec((u[:,None,None]*change).reshape(-1,3)).as_matrix().reshape(new.shape)
        positions.extend(root_delta[a:b]*u[:,None])
        q=Rotation.from_matrix(new.reshape(-1,3,3)).as_quat().reshape(len(t),22,4)
        for i in range(1,len(q)):
            q[i]*=np.where((q[i]*q[i-1]).sum(-1)>=0,1.,-1.)[:,None]
        quats.extend(q)
        dq=[]
        for stamp,anchor in [(t[0],q[0]),(t[-1],q[-1])]:
            nearby=full(parent.ref.at(np.array([stamp-h,stamp+h])))
            qq=Rotation.from_matrix(nearby.reshape(-1,3,3)).as_quat().reshape(2,22,4)
            qq*=np.where((qq*anchor).sum(-1)>=0,1.,-1.)[:,:,None]
            dq.append((qq[1]-qq[0])/(2*h))
        slopes.append(dq)
    summary=json.loads((source/'fit_summary.json').read_text('utf8'))
    summary['jump_pose_refit'].update(native_pose_interpolation='Cubic of hemisphere-continuous local orientations, matched parent derivatives at the four window boundaries',
        controls_from=digest(source/'candidate.npz'),interpolation_method=digest(Path(__file__)))
    evidence=json.loads((source/'source.json').read_text('utf8'));evidence['single_programme_joint_trajectory']=summary
    write(folder/'source.json',evidence);write(folder/'fit_summary.json',summary)
    for name in ('candidate','trajectory'):
        with np.load(source/(name+'.npz')) as z:packet=dict(z)
        packet.update(csk_jump_absolute_quat=quats,csk_jump_absolute_quat_d1=slopes,csk_jump_position_m=positions)
        if name=='candidate':packet['source_evidence_sha256']=digest(folder/'source.json')
        else:packet['candidate_sha256']=digest(folder/'candidate.npz')
        tmp=folder/(name+'.pending.npz');np.savez_compressed(tmp,**packet);tmp.replace(folder/(name+'.npz'))
    for name in ('modes.npz','visible_observations.npz','QUERY_POSE.cmd','fit.jsonl'):
        shutil.copyfile(source/name,folder/name)


def assign_spans(name,indices,pts,prior,raw):
    """Use the previous material fit and independent image ankles for correspondence only."""
    rows=json.loads((READINGS/'material_observations.json').read_text('utf8'))['rows']
    groups=defaultdict(list)
    for r in rows:
        if r['name']==name:
            groups[r['pts']].append(r)
    obs=[]
    for j,i in enumerate(indices):
        values=groups[int(pts[i])]
        if not values:
            continue
        edges=(prior[j,:,14:31]+prior[j,:,31:48])*.5
        cost=[]
        for r in values:
            uv=np.asarray(r['uv'])
            distance=np.linalg.norm(uv[:,None,None,:]-edges[None],axis=-1)
            score=distance.min(axis=-1).mean(axis=0)
            foot=raw[j,15:17,:2]
            score+=.12*np.linalg.norm(foot-uv.mean(axis=0),axis=-1)
            if 'collar_uv' in r:
                score+=.22*np.linalg.norm(foot-r['collar_uv'],axis=-1)
            cost.append(score)
        which,sides=linear_sum_assignment(cost)
        for k,f in zip(which,sides):
            r=values[k];xy=r['uv']
            obs.append((j,int(f),xy[0],xy[-1],r['extent'],r['role'],r.get('toe_endpoint'),r.get('collar_uv')))
    return obs


def optimize(name,idx,clock,flight,m,project,data,old_uv,raw,raw_pose):
    j0,g0,base,coco,gear,bodyuv,gearuv,cm=[v[idx] for v in data[:-1]]
    mass=data[-1]
    n=len(idx)
    t=clock[idx]
    parents=m.ref.body.parents[:22]
    sock=np.repeat([7,8],48)
    attach=np.r_[LANDMARK,sock]
    measured=np.concatenate([coco,gear.reshape(n,96,3)],axis=1)
    fixed=T(np.einsum('nvji,nvj->nvi',g0[:,attach],measured-j0[:,attach]))
    project.camera=T(m.camera.midpoint['values'][idx])
    def uv(x):
        return project.proj(x/project.ratio,slice(None))
    oldpix=T(np.concatenate([bodyuv,gearuv.reshape(n,96,2)],axis=1))
    mid0=uv(T(measured)).detach()
    row_offset=T(m.camera.readout_times(idx))[:,None,None]*(oldpix[:,:,1:2]/1079.-.5)
    bones=T((m.ref.body.J[:22]-m.ref.body.J[parents])*m.ref.body.scale*project.ratio)
    body_assoc=np.r_[np.arange(22),7,8]
    mass_loc=T(np.einsum('nvji,nvj->nvi',g0[:,body_assoc],cm-j0[:,body_assoc]))
    seg_weights=T(mass)
    orig=T(base)
    pose=T(Rotation.from_rotvec(raw_pose[idx].reshape(-1,3)).as_matrix().reshape(n,21,3,3))
    dp=torch.nn.Parameter(T(np.zeros((n,3))))
    ang=torch.nn.Parameter(T(np.zeros((n,22,3))))
    ramp=np.clip(np.minimum(t-t[0],t[-1]-t)/.16,0,1)
    ramp=T(ramp*ramp*(3-2*ramp))[:,None]
    def evaluate():
        rot=orig@matrix(qexp(ang*ramp[:,:,None]))
        loc=[T(j0[:,0])+dp*ramp*.2];glob=[rot[:,0]]
        for k in range(1,22):
            p=parents[k]
            loc.append(loc[p]+rotate(glob[p],bones[k]))
            glob.append(glob[p]@rot[:,k])
        J=torch.stack(loc,1);G=torch.stack(glob,1)
        points=J[:,attach]+rotate(G[:,attach],fixed)
        uv_delta=uv(points)-mid0
        velocity=torch.gradient(uv_delta,spacing=(.02,),dim=0)[0]
        pix=oldpix+uv_delta+row_offset*velocity
        com=((J[:,body_assoc]+rotate(G[:,body_assoc],mass_loc))*seg_weights[None,:,None]).sum(1)
        return pix[:,:17],pix[:,17:].reshape(n,2,48,2),rot,com,J,G,points[:,17:].reshape(n,2,48,3)

    image=raw[idx]
    conf=np.clip((image[:,:17,2]-.6)/2.6,0,1)
    w=T(conf*np.array([.35,.27,.27,.28,.28,1,1,1,1,1,1,.65,.65,1.55,1.55,1.4,1.4]))
    target=T(image[:,:17,:2])
    foot=T(np.stack([image[:,[19,17],:2],image[:,[22,20],:2]],axis=1))
    foot_w=T(np.clip((image[:,[19,17,22,20],2].reshape(n,2,2)-1)/2.6,0,1))
    observations=assign_spans(name,idx,m.pts,old_uv[idx],image)
    ri=np.array([v[0] for v in observations]);rf=np.array([v[1] for v in observations])
    tips=T(np.array([[v[2],v[3]] for v in observations]))
    full=T([v[4]=='complete' for v in observations])
    train=T([v[5]=='fit' for v in observations])
    direct=T([{'first':-1,'last':1}.get(v[6],0) for v in observations])
    def steel_errors(equip):
        edge=(equip[ri,rf,14:31]+equip[ri,rf,31:48])*.5
        endpoints=edge[:,[0,-1]]
        dist=torch.cdist(tips,edge)
        nearest=dist.min(-1).values
        # Partly exposed steel constrains the observed piece only.
        e1=(tips-endpoints).norm(dim=-1).mean(1)
        e2=(tips.flip(1)-endpoints).norm(dim=-1).mean(1)
        match=torch.where(direct==1,e1,torch.where(direct==-1,e2,torch.minimum(e1,e2)))
        return nearest.mean(1)*(1-.5*full)+.5*full*match

    # Fit the physical centre of mass in the rink on the source flight span.
    air=(t>=flight[0])&(t<=flight[1])
    sec=t[air]-np.mean(t[air])
    design=np.stack([np.ones_like(sec),sec],1)
    residual=T(np.eye(len(sec))-design@np.linalg.pinv(design))
    gravity=T(np.stack([0*sec,0*sec,-4.905*sec**2],1))
    old_edges=T((old_uv[idx,:,14:31]+old_uv[idx,:,31:48])*.5)
    ridge=json.loads((READINGS/'native_ridges.json').read_text('utf8'))
    ridge_i=[];ridge_side=[];ridge_xy=[]
    for r in ridge:
        if r['name']!=name or r['role']!='fit':
            continue
        if (name=='3T' and r['i']==24 and r['slot']==1) or (name=='2A' and 57<=r['i']<=65 and r['kind']=='bright'):
            continue
        j=int(np.searchsorted(m.pts[idx],r['pts']))
        uvline=np.array(r['uv'])
        if len(uvline)<2:continue
        uvline=uvline[np.linspace(0,len(uvline)-1,8).round().astype(int)]
        edges=(old_uv[idx[j],:,14:31]+old_uv[idx[j],:,31:48])*.5
        side=np.linalg.norm(edges[:,None]-uvline[None,:,None],axis=-1).min(-1).mean(-1).argmin()
        ridge_i.append(j);ridge_side.append(side);ridge_xy.append(uvline)
    ridge_xy=T(np.asarray(ridge_xy))
    # The original image silhouettes are either individual boots or the union
    # when one boot obscures the other. Preserve that distinction in the loss.
    sil=json.loads((READINGS/'silhouettes.json').read_text('utf8'))
    axes=T(sil['normals'])
    hull=[r for r in sil['rows'] if r['name']==name]
    hi=np.array([np.searchsorted(m.pts[idx],r['pts']) for r in hull])
    hf=np.array([r['foot'] for r in hull])
    hs=T([r['support'] for r in hull])
    # Recheck full visible steel, including cases where the centreline is
    # correct but the boot hides it from the source camera.
    feedback=WORK/'jump_refit/jump_rasters.json'
    contact_fit=OUT.name=='jump_contact_motion'
    continuous=contact_fit or OUT.name=='jump_motion'
    finish=continuous or OUT.name=='jump_final'
    polish=finish or OUT.name=='jump_refit_polish'
    if polish:
        measured_rows=json.loads(feedback.read_text('utf8'))['frame_rows']
        ref_rows=json.loads((READINGS/'r16_image_errors.json').read_text('utf8'))['r16']
        gain=np.zeros((n,2))
        for r in measured_rows:
            if r['folder']!='jump_refit' or r['name']!=name or 'ridge' not in r:continue
            j=int(np.searchsorted(m.pts[idx],r['pts']))
            prior_errors=[v['q50'] for v in ref_rows if v['mode']=='native' and v['pts']==r['pts']]
            if prior_errors:
                gain[j]=np.clip((r['ridge']['median']-np.median(prior_errors)-2)/6,0,4)
        gain=T(np.maximum(gain,gaussian_filter1d(gain,1.4,axis=0)))
        with np.load(READINGS/'result.npz') as ref,np.load(BASE/'result.npz') as parent:
            correct_R=T(ref['skate_R_world_mid'][idx])
            mount=T(g0[:,[7,8]].swapaxes(-1,-2)@parent['skate_R_world_mid'][idx])
        traced=json.loads((READINGS/'steel_source_pixels.json').read_text('utf8'))
        ti=[];clicks=[]
        for r in traced:
            if r['name']!=name or not r['clicks']:continue
            ti.append(int(np.searchsorted(m.pts[idx],r['pts'])))
            cloud=np.asarray(r['clicks'])+r['crop'][:2]
            clicks.append(cloud[np.linspace(0,len(cloud)-1,36).astype(int)])
        clicks=T(np.stack(clicks))
    if finish:
        # Start from the reviewed four-jump solution. Retain the registered
        # parent as the zero correction at every window boundary.
        seed_folder='jump_motion' if contact_fit else ('jump_final' if continuous else 'jump_refit_polish')
        with np.load(WORK/seed_folder/'candidate.npz') as seed:
            pick=np.searchsorted(seed['csk_jump_seconds'],t-clock[0])
            seed_r=Rotation.from_quat(seed['csk_jump_delta_quat'][pick].reshape(-1,4)).as_rotvec().reshape(n,22,3)
            with torch.no_grad():
                ang.copy_(T(seed_r)/ramp[:,:,None].clamp_min(.001))
                dp.copy_(T(seed['csk_jump_position_m'][pick])/(.2*ramp.clamp_min(.001)))
        with np.load(BASE/'result.npz') as z:
            surface_world=z['skate_upper_world_mid'][idx]
        surface_local=T(np.einsum('nfji,nfvj->nfvi',g0[:,[7,8]],surface_world-j0[:,[7,8],None]))
        chip=json.loads((READINGS/'chip_meta.json').read_text('utf8'))[name]
        boxes=T(chip['boxes'])
        with np.load(READINGS/'source_masks.npz') as z:binary=z[name].any(1)
        boundary=[];distances=[]
        rng=np.random.default_rng(1022)
        for outline,bb in zip(binary,chip['boxes']):
            u=cv2.findContours(outline.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
            contour=np.concatenate(u).reshape(-1,2) if u else np.zeros((1,2))
            sample=contour[rng.choice(len(contour),64,replace=len(contour)<64)]
            scale=(np.asarray(bb[2:])-bb[:2])/[200,104]
            boundary.append((sample+.5)*scale+bb[:2]-.5)
            distances.append(cv2.distanceTransform((~outline).astype('u1'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)*np.mean(scale))
        boundary=T(np.stack(boundary));sdf=T(np.stack(distances))[:,None]
        shell_bias=T(np.repeat((gearuv-uv(T(gear.reshape(n,-1,3))).detach().cpu().numpy().reshape(n,2,48,2)).mean(2,keepdims=True),surface_world.shape[2],axis=2))
        valid_mask=T(binary.sum((1,2))>70)
    if contact_fit:
        template=m.ref.binding.packet()['template']
        steel_faces=template['faces'][np.isin(template['face_parts'],['steel_runner','toe_pick_head'])]
        solid=T(template['vertices'][np.unique(steel_faces)]*project.ratio)
        with np.load(BASE/'result.npz') as z:
            mount_offset=T(np.einsum('nfji,nfj->nfi',g0[:,[7,8]],z['skate_origin_world_mid'][idx]-j0[:,[7,8]]))
        off,on=flight;last={'3F':1,'3T':0,'2A':0,'3Lz':1}[name]
        # The last toe assist is brief. The Axel glides on the same blade.
        last_duration=.14 if name=='2A' else .035
        samples=np.r_[np.linspace(off-last_duration,off,5),np.arange(on,on+.18,.02)]
        support_feet=np.r_[np.full(5,last),np.ones(len(samples)-5,int)]
        earlier=np.searchsorted(t,samples,side='right').clip(1,n-1)-1
        fraction=T((samples-t[earlier])/.02)
    lower=[1,2,4,5,7,8]
    initial=evaluate()
    hist=[]
    opt=torch.optim.Adam([ang,dp],lr=.011 if finish else .028)
    for it in range(301):
        body,equip,rot,com,J,G,shoe_m=evaluate()
        errors=steel_errors(equip)
        shell=torch.stack([equip[:,:,[0,7]].mean(2),equip[:,:,[1,8]].mean(2)],dim=2)
        L=(robust(body-target,13).mean(-1)*w).mean()
        L+=.42*(robust(shell-foot,12).mean(-1)*foot_w).mean()
        L+=1.4*(robust(errors,12)*train).sum()/train.sum()
        mid=(equip[:,:,14:31]+equip[:,:,31:48])*.5
        # On an end-on or obscured blade the old image-registered material
        # curve provides orientation continuity. The visible line can move it.
        L+=.40*robust(mid-old_edges,8).mean()
        L+=1.05*robust(torch.cdist(ridge_xy,mid[ridge_i,ridge_side]).amin(-1),7).mean()
        shell_bounds=(equip@axes.T).amax(2)
        projected=torch.cat([shell_bounds,shell_bounds.amax(1,keepdim=True)],1)[hi,hf]
        L+=.48*robust(torch.relu((projected-hs).abs()-3.),8).mean()
        if polish:
            # Fit the independently visible highlights as unlabelled material.
            # Direction and identity during overlap remain tied to each leg.
            L+=2.8*robust(torch.cdist(clicks,mid[ti].reshape(len(ti),-1,2)).amin(-1),6).mean()
            roll_cost=((G[:,[7,8]]@mount-correct_R).square().mean(dim=(-1,-2)))
            L+=15000*(roll_cost*gain).sum()/max(1.,float(gain.sum().item()))
            # In the spinning pelvis frame the tucked legs retain their shape.
            # Penalize unobserved opening and recrossing over several exposures.
            rel_j=rotate(G[:,:1].transpose(-1,-2),J[:,[4,5,7,8]]-J[:,:1])
            central=rel_j[air]
            for lag,strength in [(1,165000),(3,21000)]:
                L+=strength*(central[lag*2:]-2*central[lag:-lag]+central[:-2*lag]).square().mean()
            L+=30000*torch.relu(.078-(J[:,7]-J[:,8]).norm(dim=-1)).square().mean()
            L+=1000*((rot[1:,[7,8]]-rot[:-1,[7,8]])**2).mean()
        if finish:
            # Fit the actual boot upper, including the cuff, against the image
            # mask. Rays on overlapping boots may land on either visible shell.
            shell_xyz=J[:,[7,8],None]+rotate(G[:,[7,8],None],surface_local)
            shell_uv=uv(shell_xyz.reshape(n,-1,3)).reshape(n,2,-1,2)+shell_bias
            cloud=torch.cat([shell_uv,mid],2).flatten(1,2)
            grid=2*(cloud-boxes[:,None,:2])/(boxes[:,None,2:]-boxes[:,None,:2])-1
            outside=torch.nn.functional.grid_sample(sdf,grid[:,:,None],padding_mode='border',align_corners=False)[:,0,:,0]
            dist=torch.cdist(boundary,cloud).amin(-1)
            L+=1.5*((robust(torch.relu(outside-1.5),7).mean(1)+robust(torch.relu(dist-2.),7).mean(1))*valid_mask).mean()
            # Suppress isolated joint reversals during free-leg extension,
            # including landing, when the pelvis is already decelerating.
            step=rot[:-1,lower].transpose(-1,-2)@rot[1:,lower]
            L+=8500*(step[1:]-step[:-1]).square().mean()
        if continuous:
            steel_world=(shoe_m[:,:,14:31]+shoe_m[:,:,31:48])*.5
            points=steel_world[:,:,[0,8,16]]
            change=(points[2:]-2*points[1:-1]+points[:-2])/.02
            magnitude=change.norm(dim=-1)
            L+=26*change.square().mean()+110*(change[1:]-change[:-1]).square().mean()
            excess=torch.relu(magnitude-2.7)
            L+=150*excess.square().mean()+6*excess.amax().square()
            root_inc=rot[:-1,0].transpose(-1,-2)@rot[1:,0]
            L+=900*(root_inc[1:]-root_inc[:-1]).square().mean()
        if contact_fit:
            att=G[:,[7,8]]@mount
            origin=J[:,[7,8]]+rotate(G[:,[7,8]],mount_offset)
            steel_z=origin[:,:,2]+(att[:,:,2,:]@solid.T).amin(-1)
            z0=steel_z[earlier,support_feet];z1=steel_z[earlier+1,support_feet]
            height=z0+(z1-z0)*fraction
            gap=torch.relu(height.abs()-.028)
            L+=285000*gap.square().mean()+14000*gap.amax().square()
            if it in (0,300):
                log('contact_band',jump=name,iteration=it,event_height_cm=(100*height[[4,5]]).detach().cpu().tolist())
        # Only a weak image prior on the overall displacement of the hips is needed.
        L+=24*(ang*ramp[:,:,None]).square().mean()+150*(dp*ramp*.2).square().mean()
        # Keep anatomically local thigh/shank/foot motion coherent through rotations.
        L+=295*(rot[:,lower]-pose[:,np.array(lower)-1]).square().mean()
        L+=245*(rot[:,[4,5]]-pose[:,[3,4]]).square().mean()
        rel=rot[:-1,1:].transpose(-1,-2)@rot[1:,1:]
        L+=900*(rel[1:]-rel[:-1]).square().mean()+65*(rel-torch.eye(3,device=rel.device)).square().mean()
        L+=85*(ang[2:]-2*ang[1:-1]+ang[:-2]).square().mean()
        ball=residual@(com[air]-gravity)
        L+=750000*ball.square().mean()
        L+=200000*((com[2:]-2*com[1:-1]+com[:-2])**2).mean()
        support=(t<flight[0]-.03)|(t>flight[1]+.03)
        # Hinge with a broad soft band on stance height and its inter-frame changes.
        low=shoe_m[:,:,14:,2].amin(2)
        prior=T(gear[:,:,14:,2].min(2))
        stance=T(support[:,None]&(gear[:,:,14:,2].min(2)<.085))
        L+=36000*(torch.relu((low-prior).abs()-.025).square()*stance).mean()
        L+=26000*(torch.relu(-low-.035).square()).mean()
        if it in (0,100,200,300):
            hist.append(float(L.detach()))
            if continuous:
                log('world_blade_velocity_change',jump=name,iteration=it,
                    p95_max_model_mps=np.percentile(magnitude.detach().cpu().numpy(),[95,100]).tolist())
        if it==300:break
        opt.zero_grad();L.backward();opt.step()
        if it in (149,239):
            for par in opt.param_groups:par['lr']*=.38
    def scoring(state):
        body,equip,rot,com,J,G,shoe=state
        err=steel_errors(equip).detach().cpu().numpy()
        be=(body-target).norm(dim=-1).detach().cpu().numpy()
        split=np.array([r[5]=='check' for r in observations])
        c=(residual@(com[air]-gravity)).detach().cpu().numpy()
        return dict(steel_fit_median=float(np.median(err[~split])),steel_check_n=int(split.sum()),
            steel_check_median=float(np.median(err[split])),steel_check_p90=float(np.percentile(err[split],90)),
            knees_ankles_median=float(np.median(be[:,13:17])),body_median=float(np.median(be)),
            com_ballistic_xyz_rms_m=np.sqrt(np.mean(c*c,axis=0)).tolist(),
            screenshots={str(s):be[np.argmin(abs(t-s)),13:17].tolist() for s in [48.52,77.98] if t.min()<s<t.max()})
    log(name,history=hist,before=scoring(initial),after=scoring(evaluate()))
    q=qexp(ang*ramp[:,:,None]).detach().cpu().numpy().astype(float)
    return (dp*ramp*.2).detach().cpu().numpy().astype(float),q


def run():
    OUT.mkdir(exist_ok=True)
    model=ProgrammeMotion(BASE);project=Projection(model)
    log('inputs',parent=digest(BASE/'candidate.npz'),material=digest(READINGS/'material_observations.json'),
        pose=digest(WORK/'visible_programme/wholebody133.npz'))
    with np.load(BASE/'result.npz') as z:
        loc=z['local_R_mid'];root=z['Q_world_mid']
        data=[z['native22_world_mid'],z['native_body_FK_world_R_mid'],np.concatenate([root[:,None],loc],1),
              z['COCO_world_mid'],z['gear_world_mid'],z['COCO_uv'],z['equipment_uv'],
              z['com_segment_centres_world_m'],z['com_segment_mass_fractions']]
    raw=np.load(WORK/'visible_programme/wholebody133.npz')['raw']
    prior=np.load(prepared/'input.npz')['pose_axis_angle']
    old_uv=np.load(READINGS/'result.npz')['equipment_uv']
    clock=model.pts/12800.
    offsets=[0];times=[];pos=[];quats=[]
    for name,a,b,off,on in WINDOWS:
        idx=np.flatnonzero((clock>=a)&(clock<=b))
        p,q=optimize(name,idx,clock,(off,on),model,project,data,old_uv,raw,prior)
        times.extend(clock[idx]-clock[0]);pos.extend(p);quats.extend(q);offsets.append(len(times))
    fields=dict(csk_jump_offsets=offsets,csk_jump_seconds=times,csk_jump_position_m=pos,csk_jump_delta_quat=quats)
    summary=json.loads((BASE/'fit_summary.json').read_text('utf8'))
    summary['jump_pose_refit']=dict(parent=digest(BASE/'candidate.npz'),source_windows=WINDOWS,
        material=digest(READINGS/'material_observations.json'),method=digest(Path(__file__)),
        source_inputs={f:digest(READINGS/f) for f in ('native_ridges.json','steel_source_pixels.json','silhouettes.json','source_masks.npz')},
        contact_event_source=digest(BASE/'jump_dynamics/jump_dynamics.json'),
        scope='Clamped, source-clock local body rotations and pelvis corrections on four disjoint windows.')
    source=json.loads((BASE/'source.json').read_text('utf8'));source['single_programme_joint_trajectory']=summary
    write(OUT/'fit_summary.json',summary);write(OUT/'source.json',source)
    for name in ('candidate','trajectory'):
        with np.load(BASE/(name+'.npz')) as z:packet=dict(z)
        packet.update(fields)
        if name=='candidate':packet['source_evidence_sha256']=digest(OUT/'source.json')
        else:
            with np.load(OUT/'candidate.npz') as full:
                compact_leg_frames(packet,full)
            packet['candidate_sha256']=digest(OUT/'candidate.npz')
        tmp=OUT/(name+'.pending.npz');np.savez_compressed(tmp,**packet);tmp.replace(OUT/(name+'.npz'))
    save_contact_events(OUT)
    shutil.copyfile(BASE/'visible_observations.npz',OUT/'visible_observations.npz')
    query=(BASE/'QUERY_POSE.cmd').read_text('utf8').replace(str(BASE),'%~dp0.')
    (OUT/'QUERY_POSE.cmd').write_text(query,'utf8')
    log('saved',sha256=digest(OUT/'candidate.npz'))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--polish',action='store_true')
    parser.add_argument('--finish',action='store_true')
    parser.add_argument('--continuous',action='store_true')
    parser.add_argument('--interpolate',action='store_true')
    parser.add_argument('--contact-fit',action='store_true')
    args=parser.parse_args()
    if args.polish:OUT=WORK/'jump_refit_polish'
    if args.finish:OUT=WORK/'jump_final'
    if args.continuous:OUT=WORK/'jump_motion'
    if args.contact_fit:OUT=WORK/'jump_contact_motion'
    if args.interpolate and args.contact_fit:finish_continuous_pose(OUT,WORK/'four_jumps')
    elif args.interpolate:finish_continuous_pose()
    else:run()

