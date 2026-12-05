"""Refit rigid skate material and articulated flight on the original exposure clock."""
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_film_articulation import facial_material
from .programme_held_pose import ease
from .programme_mass_height import synchronize_native_root
from .programme_photo_motion import BODY_IDS, _part_guard
from .programme_seed import log, write_packet
from .programme_spin_projection import source_projection, transport_contact_signs
from .programme_subject_evidence import load as subject_evidence
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, quat_matrices
from .programme_world_player import equipment


def photographed_rows(rows, pts, runners):
    """Resolve ambiguous pairs together. Repeat views of a known foot can share that material."""
    output=[]
    for tick in sorted({r['pts'] for r in rows}):
        group=[r for r in rows if r['pts']==tick]
        i=int(np.searchsorted(pts,tick))
        if i==len(pts) or pts[i]!=tick:
            raise ValueError('Blade reading missing from exposure clock')
        unknown=[r for r in group if r['side']<0]
        sides={id(r):r['side'] for r in group}
        if unknown:
            d=[]
            for r in unknown:
                obs=np.array(r['uv'])
                a=runners[i,:,0];v=runners[i,:,-1]-a
                u=np.clip(((obs[:,None]-a)*v).sum(-1)/np.maximum((v*v).sum(-1),1.),0,1)
                d.append(np.linalg.norm(obs[:,None]-a-u[:,:,None]*v,axis=-1).mean(0))
            for k,side in zip(*linear_sum_assignment(d)):
                sides[id(unknown[k])]=int(side)
        for r in group:
            if sides[id(r)]<0:raise ValueError('More distinct runner fragments than feet')
            output.append((i,sides[id(r)],r))
    return output


def fit(reg,out,path,dest,readings,evidence,flow_folder,stance,iterations=600,*,pair_readings=None,image_parent=None,blur_readings=None,body_outlines=False,transfer_outline_parent=None,exit_readings=None):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix

    def T(x):
        return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    def I(x):
        return torch.as_tensor(x,dtype=torch.long,device='cuda')
    def mv(A,x):
        return (A@x[...,None])[...,0]
    def robust(e,w,s):
        return ((torch.sqrt(1+(e/s).square().sum(-1))-1)*w).sum()/w.sum().clamp_min(1.)
    rec,clock,_,camera=calibration(reg)
    if body_outlines and image_parent is None:
        raise ValueError('The body-outline pass also needs the photographed skate geometry')
    model=ProgrammeMotion(path);p=dict(model.packet);cfg=json.loads(readings.read_text(encoding='utf8'))
    if rec['source']['sha256']!=cfg['source_sha256'] or _sha256(readings)!=str(p['jump_steel_source_sha256']):
        raise ValueError('Blade evidence mismatch')
    parts=[];gains=[];flight=[];support=[];track=[];trust=[];ground=[];airclear=[]
    scale=camera.info['metres_per_scene_unit']
    with np.load(stance) as z:weights=z['weight'];np.testing.assert_array_equal(z['pts'],clock)
    for k,name in enumerate(p['filmed_jump_names']):
        lo,hi=cfg['windows'][name];off,on=p['filmed_jump_transitions_s'][k]
        ids=np.flatnonzero((model.times>=lo)&(model.times<=hi));t=model.times[ids];parts.append(ids)
        gains.append(ease((t-t[0]-.021)/.16)*ease((t[-1]-.021-t)/.16))
        if exit_readings is not None:
            gains[-1]*=ease((t-on+.23)/.11)*ease((on+.43-t)/.15)
        elif transfer_outline_parent is not None:
            near=np.minimum(abs(t-off),abs(t-on))
            gains[-1]*=ease((.27-near)/.11)*(
                1-ease((t-off-.05)/.08)*ease((on-.05-t)/.08))
        elif body_outlines:
            gains[-1]*=ease((t-off-.016)/.050)*ease((on-.016-t)/.050)
        inside=(t>off)&(t<on)
        flight.append(np.where((t>=off+.019)&(t<=on-.019),k,-1))
        side=cfg['takeoff_side'][name];wear=weights[ids].copy()**3
        wear[(t>off-.12)&(t<on+.15)]=0
        for foot,delta,left,right in [(side,t-off,-.095,.001),(1,on-t,-.20,.001)]:
            named=(delta>=left)&(delta<=right);wear[named,foot]=1
        wear[inside]=0
        support.append(wear)
        # Near departure/arrival fit the named material to a continuous rise
        # from the ice. Average speed in the first exposure is smaller at a
        # rolled toe pick than the vertical COM speed.
        start=np.maximum(0,t-off);end=np.maximum(0,on-t)
        contact=np.full((len(t),2),np.nan)
        for foot,delta,coef in [(side,t-off,1.3),(1,on-t,1.15)]:
            valid=(delta>0)&(delta<.036)
            contact[valid,foot]=coef*(delta[valid]-.014*(-np.expm1(-delta[valid]/.014)))
        ground.append(contact)
        airclear.append(np.minimum(np.minimum(start,end)*.85,.038))
        with np.load(flow_folder/(name+'_tracks.npz')) as z:
            if str(z['source_sha256'])!=cfg['source_sha256'] or str(z['reads_sha256'])!=_sha256(readings):raise ValueError('Flow source mismatch')
            ix=np.searchsorted(z['pts'],clock[ids]).clip(0,len(z['pts'])-1)
            track.append(z['uv'][ix]);trust.append(z['weight'][ix]*(z['pts'][ix]==clock[ids])[:,None,None])
    ids=np.concatenate(parts);t=model.times[ids];pts=clock[ids]
    with np.load(evidence) as z:
        np.testing.assert_array_equal(z['pts'],clock)
        if str(z['source_sha256'])!=cfg['source_sha256']:raise ValueError('Pose clock mismatch')
        photo=z['photo'][ids,:23]
    sub=subject_evidence(p,out,clock,camera.shot_ids)
    prob=np.isin(pts,sub['pts']) if sub is not None else np.zeros(len(pts),bool)
    ref,xyz=source_projection(camera,model,ids,facial_material(p))
    _,jac=camera.with_jacobian(xyz/scale,ids);U,J=T(ref),T(jac/scale)
    s=model(t);j,r=s['joints'],s['rotations'];origin=j[:,:1]
    photo_body=photo[:,5:17];dist=np.linalg.norm(photo_body[:,:,:2]-ref[:,:12],axis=2)
    confidence=np.where(prob[:,None],(photo_body[:,:,2]-.30)/.55,(photo_body[:,:,2]-1.15)/2.2)
    landmark=T(np.nan_to_num(photo_body[:,:,:2]));weight=T(np.nan_to_num(np.clip(confidence,0,1)**1.5/(1+(dist/65.)**6)))
    if body_outlines:
        mattes=[];rois=[];qualities=[];sections=[];section_weights=[]
        for name,part in zip(p['filmed_jump_names'],parts):
            with np.load(flow_folder/(name+'_body_outline.npz')) as z:
                if str(z['source_sha256'])!=cfg['source_sha256'] or str(z['parent_sha256'])!=_sha256(transfer_outline_parent or path):
                    raise ValueError('Body outlines and parent differ')
                np.testing.assert_array_equal(z['clock'],clock[part])
                mattes.append(z['distance']);rois.append(z['roi']);qualities.append(z['quality'])
                sections.append(z['section']);section_weights.append(z['section_w'])
        field_body=T(np.concatenate(mattes))[:,None];roi=T(np.concatenate(rois));wi=T(np.clip((np.concatenate(qualities)-.42)/.4,0,1)*np.concatenate(gains))
        band=T(np.concatenate(sections));band_w=T(np.concatenate(section_weights))
        face_photo=T(np.nan_to_num(photo[:,:5,:2]))
        dd=np.linalg.norm(photo[:,:5,:2]-ref[:,12:17],axis=-1)
        conf=np.where(prob[:,None],(photo[:,:5,2]-.38)/.52,(photo[:,:5,2]-1.4)/2.2)
        face_w=T(np.nan_to_num(np.clip(conf,0,1)**2/(1+(dd/40.)**8)))*wi[:,None]
        px_per_m=T(np.linalg.norm(jac[:,8],axis=2).mean(1)/scale)
    if exit_readings is not None:
        exit_data=json.loads(exit_readings.read_text(encoding='utf8'))
        if exit_data['source_sha256']!=cfg['source_sha256']:raise ValueError('Wrong landing source')
        named_i=[];named_f=[];named_uv=[];common_i=[];common_uv=[];common_radius=[]
        for row in exit_data['rows']:
            ix=np.searchsorted(pts,row['pts'])
            if pts[ix]!=row['pts']:raise ValueError('Landing exposure is absent')
            for foot,key in enumerate(('left_uv','right_uv')):
                if key in row:
                    named_i.append(ix);named_f.append(foot);named_uv.append(row[key])
            if 'pair_uv' in row:
                common_i.append(ix);common_uv.append(row['pair_uv']);common_radius.append(row['pair_radius_px'])
        ni,nf,nu=I(named_i),I(named_f),T(named_uv)
        ci,cu,cr=I(common_i),T(common_uv)[:,None],T(common_radius)[:,None]
    runner=ref[:,19:31].reshape(-1,2,6,2)[:,:,3:]
    rows=list(cfg['rows'])
    if pair_readings is not None:
        extra_reads=json.loads(pair_readings.read_text(encoding='utf8'))
        if extra_reads['parent_reads_sha256']!=_sha256(readings) or extra_reads['source_sha256']!=cfg['source_sha256']:
            raise ValueError('Supplemental jump source mismatch')
        rows.extend(extra_reads['rows'])
    if blur_readings is not None:
        revised=json.loads(blur_readings.read_text(encoding='utf8'))
        if revised['source_sha256']!=cfg['source_sha256']:raise ValueError('Wrong common-view source')
        changed={r['pts'] for r in revised['rows']}
        rows=[r for r in rows if r['pts'] not in changed or r['side']>=0]+revised['rows']
    samples=photographed_rows([v for v in rows if v['role']=='fit'],pts,runner)
    ii=[];ss=[];uv=[];ww=[]
    for i,side,row in samples:
        for xy in row['uv']:
            ii.append(i);ss.append(side);uv.append(xy);ww.append(1. if len(row['uv'])==2 else .57)
    mi,ms,target,mw=I(ii),I(ss),T(uv),T(ww)
    segments=[(i,side,np.asarray(row['uv'])) for i,side,row in samples if len(row['uv'])==2]
    si,sf,ends=zip(*segments)
    si,sf,ends=I(si),I(sf),T(np.stack(ends))
    observed=ends[:,1]-ends[:,0]
    span=observed.norm(dim=-1).clamp_min(1.)
    track=T(np.concatenate(track));tw=T(np.concatenate(trust)**1.4)
    image_terms=image_parent is not None
    if image_terms:
        dense=[];matte=[];offsets=[];bound=[];strength=[]
        for k,(name,part) in enumerate(zip(p['filmed_jump_names'],parts)):
            packet=json.loads((flow_folder/(name+'_patch.json')).read_text(encoding='utf8'))
            if packet['reads_sha256']!=[_sha256(readings),_sha256(pair_readings)] or packet['parent_sha256']!=_sha256(image_parent):
                raise ValueError('Image patch parent or source readings differ')
            dense.extend(packet['observations'])
            with np.load(flow_folder/(name+'_matte.npz')) as z:
                np.testing.assert_array_equal(z['pts'],clock[part])
                if str(z['parent_sha256'])!=_sha256(image_parent) or str(z['source_sha256'])!=cfg['source_sha256']:
                    raise ValueError('Image contour parent or broadcast differ')
                gate=(model.times[part]>p['filmed_jump_transitions_s'][k,0]+.05)&(model.times[part]<p['filmed_jump_transitions_s'][k,1]-.045)
                matte.append(z['distance']*gate[:,None,None]);offsets.append(z['origin'])
                bound.append(z['target']);strength.append(z['weight']*gate[:,None])
        alpha=T(np.linspace(0,1,6))
        # Two leather sidewalls and their crossbars share the ankle transform.
        le=np.r_[np.arange(7),np.arange(7,14),np.arange(7)]
        re=np.r_[np.roll(np.arange(7),-1),7+np.roll(np.arange(7),-1),np.arange(7,14)]
        le,re=I(le),I(re)
        field=T(np.concatenate(matte))[:,None];org=T(np.concatenate(offsets))
        outline=T(np.concatenate(bound));weight_out=T(np.concatenate(strength))
        ir=[];side_r=[];coords=[];quality=[]
        for obs in dense:
            for xy in obs['uv']:
                ir.append(np.searchsorted(pts,obs['pts']));side_r.append(obs['side']);coords.append(xy);quality.append(obs['weight'])
        pi,pf,pp,pw=I(ir),I(side_r),T(coords),T(quality)
    base=T(quat_matrices(p['local_quaternion'][ids,:22]))
    old=T(j[:,:22]-origin);mass=T(s['com']-origin[:,0]);zroot=T(origin[:,0,2])
    face=T(np.einsum('nfij,nfj->nfi',r[:,15,None].swapaxes(-1,-2),xyz[:,12:19]-j[:,15,None]))
    relative=T(xyz-origin);gear=T(p['mount_local_m']);shell=T(equipment(p))
    mb=I(p['mass_ids']);mf=T(p['mass_fraction']);off=T(p['mass_offsets']);inertia=T(p['mass_inertia'])
    parents=p['parents'][:22];depth=np.zeros(22,int)
    for i in range(1,22):depth[i]=depth[parents[i]]+1
    levels=[np.flatnonzero(depth==i) for i in range(1+depth.max())];inv=I(np.argsort(np.concatenate(levels)))
    blocks=[(I(ch),I(np.searchsorted(levels[k],parents[ch])),T(p['rest'][ch]-p['rest'][parents[ch]])) for k,ch in enumerate(levels[1:])]
    guard=_part_guard(p,j-origin,r,T,I)
    hand=[15]*3+[20]*15+[21]*15
    extra=T(np.einsum('nbji,nbj->nbi',r[:,hand],j[:,22:]-j[:,hand]))
    extra_rot=T(r[:,hand].swapaxes(-1,-2)@r[:,22:])
    gain=T(np.concatenate(gains))[:,None,None];stance_w=T(np.concatenate(support));bridge=np.concatenate(ground)
    bridge_w=T(np.isfinite(bridge));bridge=T(np.nan_to_num(bridge));clear=T(np.concatenate(airclear))
    fl=np.concatenate(flight);groups=[I(np.flatnonzero(fl==k)-1) for k in range(len(parts))]
    interior=I(np.flatnonzero((np.diff(t)[:-1]<.021)&(np.diff(t)[1:]<.021)))
    delta=torch.nn.Parameter(torch.zeros_like(base[...,0]));opt=torch.optim.Adam([delta],lr=.012)
    def pose():
        smooth=(torch.cat((delta[:1],delta[:-1]))+2*delta+torch.cat((delta[1:],delta[-1:])))*.25
        local=base@axis_angle_to_matrix(smooth*gain)
        pos=[torch.zeros_like(old[:,:1])];rot=[local[:,:1]]
        for ch,par,offset in blocks:
            mat=rot[-1][:,par]
            pos.append(pos[-1][:,par]+mv(mat,offset));rot.append(mat@local[:,ch])
        q=torch.cat(rot,1)[:,inv];x=torch.cat(pos,1)[:,inv]
        centres=x[:,mb]+mv(q[:,mb],off)
        x=x+(mass-(centres*mf[None,:,None]).sum(1))[:,None]
        shoes=x[:,[7,8],None]+mv(q[:,[7,8],None],gear)
        boot=x[:,[7,8],None]+mv(q[:,[7,8],None],shell)
        pts3=torch.cat((x[:,BODY_IDS],x[:,15,None]+mv(q[:,15,None],face),shoes.flatten(1,2),boot[:,:,:14].mean(2)),1)
        return local,q,x,boot,U+mv(J,pts3-relative),centres
    def momentum(q,centres,half=False):
        R=q[:,mb]
        stride=1 if half else 2
        d=R[stride:]@R[:-stride].transpose(-1,-2)
        v=torch.stack((d[...,2,1]-d[...,1,2],d[...,0,2]-d[...,2,0],d[...,1,0]-d[...,0,1]),-1)*.5
        sn=v.norm(dim=-1).clamp_min(1e-7)
        cs=(d.diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5
        omega=v*(torch.atan2(sn,cs)/sn/(.02*stride))[...,None]
        rel=centres-(centres*mf[None,:,None]).sum(1,keepdim=True)
        centre=(rel[1:]+rel[:-1])*.5 if half else rel[1:-1]
        orbital=torch.cross(centre,(rel[stride:]-rel[:-stride])/(.02*stride),dim=-1)
        tensor=R@inertia@R.transpose(-1,-2)
        spin=mv((tensor[1:]+tensor[:-1])*.5 if half else tensor[1:-1],omega)
        return ((spin+orbital)*mf[None,:,None]).sum(1)
    with torch.no_grad():
        _,q,_,old_boot,_,cm=pose();initial=momentum(q,cm)
        old_floor=old_boot[:,:,14:,2].amin(2)+zroot[:,None]
        scale_h=[max(.04,float(initial[g].mean(0).norm())) for g in groups]
    for it in range(iterations):
        local,q,x,boot,pix,cen=pose()
        rail=pix[:,19:31].reshape(-1,2,6,2)[:,:,3:]
        a=rail[mi,ms,:-1];v=rail[mi,ms,1:]-a
        u=((target[:,None]-a)*v).sum(-1)/v.square().sum(-1).clamp_min(1.)
        delta_px=a+u.clamp(0,1)[...,None]*v-target[:,None]
        near=(delta_px.square().sum(-1)).argmin(1)
        marks=robust(delta_px[torch.arange(len(mi),device='cuda'),near],mw,3.5)
        chord=rail[si,sf,-1]-rail[si,sf,0]
        # Endpoints can be reversed or partial. Penalise angular disagreement
        # only when the strip is photographed broadside over a long baseline.
        normal=(chord[:,0]*observed[:,1]-chord[:,1]*observed[:,0])/span
        direction=robust(normal[:,None],(span/40).clamp(max=1)**2,6.)
        flow=robust(rail-track,tw,4.5)
        photo_cost=robust(pix[:,:12]-landmark,weight,5.)
        reference=robust(pix[:,:19]-U[:,:19],torch.ones_like(pix[:,:19,0]),6.)
        bottom=boot[:,:,14:,2].amin(2)+zroot[:,None]
        floor=torch.relu(-.0006-bottom)
        support_err=(bottom-.0008)*stance_w
        ice=(support_err/.0025).square().mean()+.45*(torch.topk(support_err.abs().flatten(),12).values/.003).square().mean()
        ice+=(floor/.0018).square().mean()+.25*(torch.topk(floor.flatten(),10).values/.002).square().mean()
        ice+=((bottom-bridge)*bridge_w/.008).square().sum()/bridge_w.sum().clamp_min(1)
        ice+=(torch.relu(clear[:,None]-bottom)/.009).square().mean()
        h=momentum(q,cen);half=momentum(q,cen,True);hm=0.
        for k,g in enumerate(groups):
            avg=h[g].mean(0)
            hm+=((h[g]-avg)/scale_h[k]).square().sum(-1).mean()+.12*((avg-initial[g].mean(0))/scale_h[k]).square().sum()
            hm+=1.6*((half[g]-avg)/scale_h[k]).square().sum(-1).mean()
        hm/=len(groups)
        step=local[:-1].transpose(-1,-2)@local[1:]
        jerk=(step[1:]-step[:-1])[interior].square().sum((-1,-2))
        d2=(delta[2:]+delta[:-2]-2*delta[1:-1])[interior]
        smooth=(jerk/(2*.034**2)).mean()+.42*(d2/.039).square().mean()
        prior=.8*((x-old)/.050).square().mean()+.55*(delta/.24).square().mean()
        dst=q[:,hand];skin=guard(torch.cat((x,x[:,hand]+mv(dst,extra)),1),torch.cat((q,dst@extra_rot),1))
        loss=6.8*marks+2.2*direction+1.7*flow+.9*photo_cost+1.05*reference+2.8*ice+18.*hm+1.55*smooth+prior+1.05*skin
        if image_terms:
            leather=U[:,31:,None]+mv(J[:,31:,None],boot[:,:,:14]-relative[:,31:,None])
            surface=leather[:,:,le,None]*(1-alpha[None,None,None,:,None])+leather[:,:,re,None]*alpha[None,None,None,:,None]
            steel=rail[:,:,:-1,None]*(1-alpha[None,None,None,:,None])+rail[:,:,1:,None]*alpha[None,None,None,:,None]
            cloud=torch.cat((surface.flatten(2,3),steel.flatten(2,3)),2).flatten(1,2)
            grid=(cloud-org[:,None])/T([2*(field.shape[-1]-1),2*(field.shape[-2]-1)])*2-1
            outside=torch.nn.functional.grid_sample(field,grid[:,:,None],align_corners=True,padding_mode='border')[:,0,:,0]
            visible=weight_out.sum(1)>1
            containment=(torch.sqrt(1+(outside[visible]/4.).square())-1).mean()
            nearest=torch.cdist(outline,cloud).amin(-1)
            contour=robust(nearest[...,None],weight_out,4.)
            d=rail[pi,pf,1:]-rail[pi,pf,:-1];r0=rail[pi,pf,:-1]
            fraction=((pp[:,None]-r0)*d).sum(-1)/d.square().sum(-1).clamp_min(1)
            e=(r0+fraction.clamp(0,1)[...,None]*d-pp[:,None]).norm(dim=-1).amin(-1)
            image_loss=3.6*containment+3.4*contour+.95*robust(e[:,None],pw,4.5)
            loss+=image_loss
        if body_outlines:
            # Unordered image silhouette remains informative when the ankles
            # overlap. Fit the centre and thickness of each leg along its
            # length while keeping its 3-D joints, mass and attached skate.
            pa=[6,7,8,9,0,1,2,3];pb=[8,9,10,11,2,3,4,5]
            section_points=[pix[:,:17]]
            radii=[.048,.048,.03,.03,.024,.024,.052,.052,.046,.046,.027,.027,.006,.008,.008,.005,.005]
            for u in (.25,.5,.75):
                section_points.append((1-u)*pix[:,pa]+u*pix[:,pb])
                radii.extend([.049,.049,.036,.036,.032,.032,.025,.025])
            joint_uv=torch.cat(section_points,1)
            uvn=(joint_uv-roi[:,None,:2])/roi[:,None,2:]*2-1
            sd=torch.nn.functional.grid_sample(field_body,uvn[:,:,None],align_corners=False,padding_mode='border')[:,0,:,0]
            miss=torch.relu(sd+T(radii)*px_per_m[:,None]-1.8)
            bonefit=robust(miss[...,None],wi[:,None].expand_as(miss),3.3)
            # A section which contains overlapping knees represents an interval
            # for both centres. Keep the bones off the silhouette boundary.
            midpoint=band.mean(-1);halfwidth=(band[...,1]-band[...,0])*.5
            clearance=T([.043,.043,.048,.048,.032,.032])*px_per_m[:,None]
            excess=torch.relu((pix[:,6:12,0]-midpoint).abs()-(halfwidth-clearance).clamp_min(1.5))
            section=robust(excess[...,None],band_w*wi[:,None],4.5)
            shoe_dev=robust(rail-U[:,19:31].reshape(-1,2,6,2)[:,:,3:],wi[:,None,None].expand_as(rail[...,0]),4.)
            facefit=robust(pix[:,12:17]-face_photo,face_w,4.)
            stance_prior=.8*(delta/.13).square().mean()+((x-old)/.040).square().mean()
            loss=(5.8*marks+1.8*direction+1.8*image_loss+2.2*shoe_dev+
                  11.*bonefit+5.*section+1.7*photo_cost+1.6*facefit+.25*reference+
                  3.*ice+24.*hm+1.45*smooth+stance_prior+1.6*skin)
            if transfer_outline_parent is not None:
                loaded=(old_floor<.012)*wi[:,None]
                kept=(bottom-old_floor)*loaded
                footlock=kept.square().sum()/(.00095**2*loaded.sum().clamp_min(1))
                footlock+=.5*(torch.topk(kept.abs().flatten(),6).values/.0012).square().mean()
                motion=(boot-old_boot).square().sum(-1)
                stay=(motion*wi[:,None,None]).sum()/(.012**2*boot.shape[1]*boot.shape[2]*wi.sum().clamp_min(1.))
                loss=loss-2.8*ice+3.4*footlock+2.4*stay+3.*bonefit
                if exit_readings is not None:
                    centres=pix[:,31:33]
                    named=robust(centres[ni,nf]-nu,torch.ones_like(nu[:,0]),3.8)
                    combined=torch.relu((centres[ci]-cu).norm(dim=-1)-cr*.64)
                    combined=(torch.sqrt(1+(combined/3.5).square())-1).mean()
                    # The camera does not observe line-of-sight separation.
                    # Use only a soft upper bound on the distance between the
                    # two ankles while the boots occupy one compact outline.
                    separation=(x[ci,7]-x[ci,8]).norm(dim=-1)
                    compact=(torch.relu(separation-.175)/.055).square().mean()
                    tail=torch.topk((miss*wi[:,None]).flatten(),12).values.mean()/3.5
                    loss=(5.*marks+1.35*direction+1.2*image_loss+
                          8.*bonefit+4.*section+1.5*tail+1.5*photo_cost+1.1*facefit+
                          3.5*footlock+.45*ice+23.*hm+1.7*smooth+.70*stance_prior+1.4*skin+
                          8.5*named+14.*combined+4.0*compact)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if it in (int(iterations*.65),int(iterations*.85)):opt.param_groups[0]['lr']*=.34
        if it in (0,79,249,iterations-1):
            log(out,'measured_jump_articulation',version=dest.stem,iteration=it,
                terms={k:float(v.detach()) for k,v in dict(film=marks,flow=flow,ice=ice,momentum=hm,body=photo_cost,smooth=smooth,loss=loss).items()})
    with torch.no_grad():fitted=pose()[0].cpu().numpy()
    active=np.concatenate(gains)>0
    rot=Rotation.from_matrix(fitted[active].reshape(-1,3,3)).as_quat().reshape(-1,22,4)
    old_q=p['local_quaternion'];new=old_q.copy()
    new[ids[active],:22]=rot*np.where((rot*old_q[ids[active],:22]).sum(-1,keepdims=True)<0,-1.,1.)
    if np.any((new[1:]*new[:-1]).sum(-1)<0):raise ValueError('Discontinuous quaternion sheet')
    p['local_quaternion']=new;transport_contact_signs(p,old_q)
    old_root=p['pelvis_world_m'].copy();old_vel=p['pelvis_velocity_offset_m_s'].copy()
    synchronize_native_root(p);outside=np.ones(len(clock),bool);outside[ids]=False
    p['pelvis_world_m'][outside]=old_root[outside];p['pelvis_velocity_offset_m_s'][outside]=old_vel[outside]
    p.update(jump_articulation_start_sha256=_sha256(path),jump_body_photo_sha256=_sha256(evidence),
             jump_flow_sha256=np.array([_sha256(flow_folder/(name+'_tracks.npz')) for name in p['filmed_jump_names']]))
    if pair_readings is not None:p['jump_pair_source_sha256']=_sha256(pair_readings)
    if blur_readings is not None:p['jump_blur_source_sha256']=_sha256(blur_readings)
    if body_outlines:p['jump_body_outline_sha256']=np.array([_sha256(flow_folder/(n+'_body_outline.npz')) for n in p['filmed_jump_names']])
    if exit_readings is not None:p['jump_exit_boot_source_sha256']=_sha256(exit_readings)
    if image_terms:
        p['jump_outline_sha256']=np.array([_sha256(flow_folder/(n+'_matte.npz')) for n in p['filmed_jump_names']])
        p['jump_patch_sha256']=np.array([_sha256(flow_folder/(n+'_patch.json')) for n in p['filmed_jump_names']])
    write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(dest.stem+'_phase.npz'),**dict(z))

