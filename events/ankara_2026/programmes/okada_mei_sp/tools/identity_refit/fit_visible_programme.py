"""Fit the two articulated legs and rigid skates to all nine original camera shots."""
import json
import shutil
import numpy as np
import torch
from bind_continuous_contacts import sample_mount
from visual_body_controls import BASE, OUT, Projection, ProgrammeMotion, T, matrix, qexp, robust, rotate
from visible_skate_input import PROGRAMME_READINGS, material_tracks
from runner_shell_bounds import shell_vertices, directions
from runner_image_review import WORK, ROOT, digest, write
from motion_overlay import moving_projection
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from scipy.ndimage import gaussian_filter1d,maximum_filter1d


def tracks(pts):
    rows=[]
    for r in PROGRAMME_READINGS:
        bounds=[]
        for sec in sorted(r):
            if bounds and bounds[-1][1]>=sec-.10:
                bounds[-1][1]=sec+.10
            else:bounds.append([sec-.10,sec+.10])
        rows.append(material_tracks(pts,r,bounds))
    return [np.stack(v,axis=1) for v in zip(*rows)]


def unit(x):
    return x/x.norm(dim=-1,keepdim=True).clamp_min(1.e-8)


def trace_error(uv, samples):
    edge=uv[:,:,1:]-uv[:,:,:-1]
    displacement=samples[:,:,:,None]-uv[:,:,None,:-1]
    fraction=(displacement*edge[:,:,None]).sum(-1)/edge.square().sum(-1)[:,:,None].clamp_min(.001)
    error=displacement-fraction.clamp(0,1)[...,None]*edge[:,:,None]
    return (error.square().sum(-1).amin(-1)+1.e-6).sqrt()


def exposed_line(shell, cuff, line, xy, use):
    # An observed runner is outside the leather on the side away from the cuff.
    # Compare only shell material at the same longitudinal position as the mark.
    tangent=unit(line[:,:,-1]-line[:,:,0]).detach()
    normal=torch.stack((-tangent[...,1],tangent[...,0]),axis=-1)
    normal*=torch.sign(((line.mean(2)-cuff)*normal).sum(-1,keepdim=True)).detach()
    delta=shell[:,:,:,None]-xy[:,:,None]
    along=(delta*tangent[:,:,None,None]).sum(-1).abs()
    outside=(delta*normal[:,:,None,None]).sum(-1)-.65*along
    hidden=(outside.amax(2)+2).clamp_min(0)
    return (robust(hidden,8)*use).sum(2)/use.sum(2).clamp_min(1)


def register_material_feedback():
    receipt=json.loads((OUT/'video.json').read_text('utf8'))
    if receipt['model_sha256']!=digest(OUT/'candidate.npz'):
        raise ValueError('The contour measurements must come from the rendered candidate')
    with np.load(OUT/'pixel_errors.npz') as current,np.load(WORK/'tracked_ice/pixel_errors.npz') as old:
        np.testing.assert_array_equal(current['pts'],old['pts'])
        boot=current['boot']-old['boot']
        steel=old['steel']-current['steel']
        # If two independent materials disagree, retain freedom for steel.
        # Otherwise an already accurate boot silhouette anchors the warm pose.
        score=np.clip((np.nan_to_num(boot)-1.5-1.8*np.maximum(0,np.nan_to_num(steel)))/4,0,2)
        score*=np.isfinite(old['boot'])&(old['boot']<22)
        np.savez_compressed(OUT/'material_feedback.npz',pts=current['pts'],weight=score,
                            current=digest(OUT/'candidate.npz'),previous=digest(WORK/'tracked_ice/candidate.npz'))


def feet():
    m=ProgrammeMotion(BASE);project=Projection(m);ratio=project.ratio
    pts=m.pts;src=pts/12800.;n=len(src)
    cached=OUT/'mount_input.npz'
    if not cached.exists():np.savez_compressed(cached,**sample_mount(BASE))
    with np.load(cached) as z:p=dict(z)
    O=T(p['csk_origin']);R=T(p['csk_rotation']);gear=m.ref.binding.packet()
    sh,_=shell_vertices(gear)
    sh=m.ref.binding.deform(sh,m.ref.binding.rigid_upper_shape[None])[0]
    cuff=m.ref.binding.deform(gear['upper'][m.collar],m.ref.binding.rigid_upper_shape[None])[0].mean(1)
    line=gear['edges'].mean(0)[::4]
    # Collar, cap, pick, tail, heel, runner samples and outer shell.
    loc=np.stack([np.vstack((cuff[f],m.ends[0],m.tip,line[0],m.ends[1],line,sh[f])) for f in (0,1)])*ratio
    local=T(loc);last=5+len(line);blade=BladeTrajectory(BASE/'trajectory.npz')
    rolling=[]
    for ii in np.array_split(np.arange(n),100):
        tt=np.clip(src[ii,None]+m.camera.readout_times(ii)[:,None]*np.linspace(-.5,.5,5),src[0],src[-1])
        s=blade(tt.ravel())
        xyz=s['origin_m'][:,:,None]+np.einsum('nfij,fvj->nfvi',s['boot_rotation'],loc)
        rolling.append(moving_projection(m.camera,xyz.reshape(len(ii),5,-1,3)/ratio,ii)['uv'].reshape(len(ii),2,-1,2))
    px0=np.concatenate(rolling)
    rs=T(px0)-project(O[:,:,None]+rotate(R[:,:,None],local))
    with np.load(OUT/'wholebody133.npz') as z:raw=z['raw']
    foot=raw[:,[17,18,19,20,21,22]].reshape(n,2,3,3)
    toeheel=np.stack([foot[:,:,:2,:2].mean(2),foot[:,:,2,:2]],axis=2)
    mid=toeheel.mean(2)
    with np.load(BASE/'visible_observations.npz') as z:hidden=z['blocked_material']
    with np.load(ROOT/'original_boot_envelopes.npz') as z:
        heights=z['height'];weights=z['weight'];centers=z['centers'];span=z['span']
    with np.load(ROOT/'skater_motion_source_sides.npz') as z:assignment=z['assigned']
    h=np.zeros_like(heights);w=np.zeros_like(weights)
    for donor in (0,1):
        for f in (0,1):
            own=np.linalg.norm(centers[:,donor]-mid[:,f],axis=-1)
            other=np.linalg.norm(centers[:,donor]-mid[:,1-f],axis=-1)
            length=np.linalg.norm(px0[:,f,1]-px0[:,f,4],axis=-1)
            ok=(assignment[:,donor]==f)&(own<np.maximum(17,.80*span[:,donor]))&(own<other+7)
            ok&=(span[:,donor]<2.8*np.maximum(length,15))&(~hidden[:,f,:4].any(1))
            h[ok,f]=heights[ok,donor];w[ok,f]=weights[ok,donor]
    with np.load(WORK/'source_steel.npz') as z:steel=z['uv']
    manual,mw,direct=tracks(pts)
    np.savez_compressed(OUT/'programme_marks.npz',pts=pts,uv=manual,weight=mw,direct=direct)
    manual_area=mw.max(2)>0
    w[manual_area]=0
    auto_rail=np.isfinite(steel).all(-1)&~manual_area[:,:,None]
    good=(~hidden[:,:,4:last-1]).mean(2)
    auto_rail &= good[:,:,None]>.80
    good_toe=(foot[:,:,:2,2].mean(2)-.9).clip(0,2)/2
    good_heel=(foot[:,:,2,2]-.9).clip(0,2)/2
    anatomical=np.stack((good_toe,good_heel),axis=2)
    anatomical[manual_area]=0
    anatomical*=~hidden[:,:,[1,last-1]]
    # A toe/heel detector cannot separate both skates when it returns the
    # same position twice. Retain the positively identified material only.
    overlap=np.linalg.norm(mid-mid[:,::-1],axis=-1)<np.maximum(12.,.25*np.linalg.norm(toeheel[:,:,0]-toeheel[:,:,1],axis=-1))
    anatomical[overlap]*=.15
    target=T(toeheel);aw=T(anatomical)
    shell_h=T(h);shell_w=T(w);dirs=T(directions.T)
    observed=T(np.nan_to_num(steel));sw=T(auto_rail)
    anchors=T(manual);weights=T(mw)
    shots=m.camera.midpoint['shot'] if 'shot' in m.camera.midpoint else m.ref.p['shot_ids']
    with np.load(WORK/'tracked_ice/pixel_errors.npz') as z:
        err=z['steel'];boot_err=z['boot']
    band=np.zeros(n)
    for shot in np.unique(shots):
        ii=shots==shot
        e=np.r_[err[ii].ravel(),boot_err[ii].ravel()]
        band[ii]=np.nanpercentile(e,80)
    dz=T(np.array([0,0,.01]))
    derivative=(project(O+dz)-project(O)).norm(dim=-1)/.01
    band_px=T(band[:,None]);support=T(p['csk_support'])
    ref_weight=np.zeros((n,2))
    feedback=OUT/'material_feedback.npz'
    if feedback.exists():
        with np.load(feedback) as z:
            np.testing.assert_array_equal(z['pts'],pts)
            for s in np.unique(shots):
                sl=shots==s
                ref_weight[sl]=gaussian_filter1d(z['weight'][sl],1.4,axis=0)
        ref_weight[manual_area]=0
    reliable_rim=T(ref_weight)
    reference_outline=T(px0[:,:,[0,1,2,3,4]])
    contour_path=OUT/'native_outline_factors.npz'
    outline_factors=None
    if contour_path.exists():
        with np.load(contour_path) as z:
            if str(z['parent'])!=digest(BASE/'candidate.npz'):raise ValueError('Outline poses changed')
            edges=z['edge_uv'];source=z['source_uv'];normal=z['normal'];importance=z['weight']
        importance[manual_area]=0
        # Use the actual raster edge at the warm pose and transport it with
        # the closest projected points on that same rigid assembly. Tangential
        # sampling of a silhouette is arbitrary, so the normal carries more weight.
        assoc=np.empty((*importance.shape,3),int);mix=np.zeros_like(assoc,dtype='f4')
        for ii in np.array_split(np.arange(n),80):
            dist=np.linalg.norm(edges[ii,:,:,None]-px0[ii,:,None],axis=-1)
            ids=np.argpartition(dist,2,axis=-1)[...,:3]
            w3=1/(1+np.take_along_axis(dist,ids,axis=-1))**2
            assoc[ii]=ids;mix[ii]=w3/w3.sum(-1,keepdims=True)
        outline_factors=(torch.as_tensor(assoc,device='cuda'),T(mix),T(edges-source),T(normal),T(importance))
        baseline_points=T(px0)
        image_index=torch.arange(n,device='cuda')[:,None,None,None]
        sides_index=torch.arange(2,device='cuda')[None,:,None,None]
    with np.load(BASE/'result.npz') as z:J=T(z['native22_world_mid'])
    hip=J[:,1:3];bone=np.linalg.norm(p['csk_bones'][1:]*ratio,axis=-1)
    thigh,shank=T(bone[0]),T(bone[1])
    reach=thigh+shank
    pole=T(p['csk_pole']);ankle_local=T(p['csk_anchor'])
    knee_ref=project(J[:,4:6])
    knee_target=T(raw[:,13:15,:2])
    # Knee identities require agreement with the projected leg on crossed poses.
    kn=(knee_target-knee_ref).norm(dim=-1)
    kp=((kn<(knee_target-knee_ref.flip(1)).norm(dim=-1)+8)&(kn<80)).float()*T(np.clip((raw[:,13:15,2]-.9)/2.,0,1))
    same=T(shots[1:]==shots[:-1])[:,None]
    omega=torch.nn.Parameter(torch.zeros_like(O));translation=torch.nn.Parameter(torch.zeros_like(O))
    bend=torch.nn.Parameter(torch.zeros_like(O[:,:,0]))
    opt=torch.optim.Adam([omega,translation,bend],lr=.024)
    def value():
        rot=matrix(qexp(omega))@R;origin=O+.11*translation
        xyz=origin[:,:,None]+rotate(rot[:,:,None],local)
        uv=project(xyz)+rs
        axis=unit(origin+rotate(rot,ankle_local)-hip)
        normal=unit(pole-(pole*axis).sum(-1,keepdim=True)*axis)
        direction=normal*torch.cos(bend)[...,None]+torch.cross(axis,normal,dim=-1)*torch.sin(bend)[...,None]
        d=(origin+rotate(rot,ankle_local)-hip).norm(dim=-1).clamp_min(.01)
        split=(thigh.square()-shank.square()+d.square())/(2*d)
        rad=(thigh.square()-split.square()).clamp_min(.000001).sqrt()
        knee=hip+split[...,None]*axis+rad[...,None]*direction
        return xyz,uv,rot,origin,d,direction,project(knee)
    def smooth(v,weight):
        delta=v.diff(dim=0)
        return weight*((delta.square().sum(-1)*same).mean()+2*(delta.diff(dim=0).square().sum(-1)*same[1:]*same[:-1]).mean())
    for step in range(201):
        opt.zero_grad()
        xyz,uv,rot,origin,d,direction,knee=value()
        line_uv=uv[:,:,5:last]
        line_cost=trace_error(line_uv,observed)
        hand_line=trace_error(line_uv,anchors[:,:,4:])
        ew=weights[:,:,:4]
        material=(robust(uv[:,:,:4]-anchors[:,:,:4],12).sum(-1)*ew*T([12,14,38,34])).sum(2)
        material+=(robust(hand_line,8)*weights[:,:,4:]*32).sum(2)
        shell=(uv[:,:,last:]@dirs).amax(2)
        outer=torch.maximum(shell,(line_uv@dirs).amax(2))
        rim=(shell-shell_h-2).clamp_min(0)+(shell_h-outer-2).clamp_min(0)
        leather=(robust(rim,8)*shell_w).sum(2)/shell_w.sum(2).clamp_min(1)
        rail=(robust(line_cost,7)*sw).sum(2)/sw.sum(2).clamp_min(1)
        sides=uv[:,:,last:];cuff=uv[:,:,0]
        exposure=5*exposed_line(sides,cuff,line_uv,observed,sw)+25*exposed_line(sides,cuff,line_uv,anchors[:,:,4:],weights[:,:,4:])
        # On this crossing the exposed tip is the clearest material signal.
        front=T((src>=137.69)&(src<=137.91))[:,None]*weights[:,:,2]
        exposure+=65*exposed_line(sides,cuff,line_uv,anchors[:,:,2:3],front[:,:,None])
        foot_px=torch.stack([.90*uv[:,:,1]+.10*uv[:,:,4],uv[:,:,4]],2)
        keypt=(robust(foot_px-target,9).sum(-1)*aw).sum(2)
        low=xyz[:,:,2:last,2].amin(2)*derivative
        ice=(support*(low.abs()-band_px).clamp_min(0).square()+(1-support)*(-low-band_px).clamp_min(0).square())*.28
        retain_rim=(uv[:,:,[0,1,2,3,4]]-reference_outline).square().sum(-1).mean(2)*reliable_rim*10
        if outline_factors is not None:
            ids,mix,offset,norm,valid=outline_factors
            move=(uv-baseline_points)[image_index,sides_index,ids]
            diff=offset+(move*mix[...,None]).sum(3)
            signed=(diff*norm).sum(-1)
            length=diff.norm(dim=-1)
            # The per-foot tail is measured on the same source pixels used
            # in the native replay. Elevate the largest visible discrepancies.
            tail=(1+.8*(length.detach()>6))*valid
            outline=(robust(signed,9)+.30*robust(length,9))*tail
            retain_rim+=13*outline.sum(2)/tail.sum(2).clamp_min(1)
        image=(material+exposure+retain_rim+6.0*leather+4.5*rail+.48*keypt+ice+1.7*robust(knee-knee_target,9).sum(-1)*kp
               +1.8*robust(knee-knee_ref,8).sum(-1)).mean()
        prior=omega.square().sum(-1).mean()*26+translation.square().sum(-1).mean()*15+bend.square().mean()*75
        unreachable=(d-reach+.0001).clamp_min(0)+(abs(thigh-shank)-d).clamp_min(0)
        loss=image+prior+smooth(omega,250)+smooth(translation,180)+smooth(bend[:,:,None],210)+unreachable.square().mean()*950000
        loss.backward();opt.step()
        if step==145:opt.param_groups[0]['lr']=.009
        if step%50==0:print('skates',step,float(loss.detach()),flush=True)
    xyz,uv,rot,origin,d,direction,knee=value()
    p.update(csk_origin=origin.detach().cpu().numpy(),csk_rotation=rot.detach().cpu().numpy(),
             csk_pole=direction.detach().cpu().numpy(),csk_affected=np.ones((n,2)))
    np.savez_compressed(OUT/'feet_fit.npz',**p,shot=shots,band_px=band,native_before=px0,native_after=uv.detach().cpu().numpy())


def assemble():
    with np.load(OUT/'feet_fit.npz') as z:fields={k:z[k] for k in z if k.startswith('csk_')}
    for unused in ('csk_shell','csk_geometry'):
        fields.pop(unused,None)
    with np.load(OUT/'body_fit.npz') as z:fields.update({k:z[k] for k in z if k.startswith('csk_')})
    note=json.loads((BASE/'fit_summary.json').read_text('utf8'))
    doc=json.loads((BASE/'source.json').read_text('utf8'))
    evidence={'stage':'single_programme_joint_trajectory','warm_start':digest(BASE/'candidate.npz'),'source_body':digest(OUT/'wholebody133.npz'),
              'source_material':digest(OUT/'programme_marks.npz'),'ice':'per-shot pixel tolerance, soft penalty outside; no vertical projection'}
    if (OUT/'material_feedback.npz').exists():evidence['paired_native_contour_feedback']=digest(OUT/'material_feedback.npz')
    if (OUT/'native_outline_factors.npz').exists():evidence['registered_boot_pixels']=digest(OUT/'native_outline_factors.npz')
    note['source_visible_refit']=evidence;doc['single_programme_joint_trajectory']=note
    write(OUT/'source.json',doc);write(OUT/'fit_summary.json',note)
    with np.load(BASE/'candidate.npz',allow_pickle=False) as z:packet=dict(z)
    packet.update(fields,source_evidence_sha256=np.array(digest(OUT/'source.json')),
                  joint_source_fit_json=np.array(json.dumps(evidence)))
    pending=OUT/'candidate.pending.npz'
    np.savez_compressed(pending,**packet);pending.replace(OUT/'candidate.npz')
    with np.load(BASE/'trajectory.npz') as z:compact=dict(z)
    compact.update(fields,candidate_sha256=digest(OUT/'candidate.npz'))
    pending=OUT/'trajectory.pending.npz'
    np.savez_compressed(pending,**compact);pending.replace(OUT/'trajectory.npz')
    for name in ('modes.npz','visible_observations.npz'):
        shutil.copyfile(BASE/name,OUT/name)
    (OUT/'fit.jsonl').write_text(json.dumps(evidence,ensure_ascii=False)+'\n',encoding='utf8')


def refine_extended_leg():
    """Resolve depth along the rays of the photographed extended free leg."""
    path=OUT/'feet_fit.npz'
    with np.load(path) as z:p=dict(z)
    m=ProgrammeMotion(BASE);project=Projection(m);src=m.pts/12800.;f=0
    with np.load(OUT/'programme_marks.npz') as z:marked=z['weight'];pixels=z['uv']
    screen=p['native_before']
    in_frame=((screen>=0)&(screen<=[1919,1079])).all(-1).any(2)|(marked.max(2)>0)
    # The opening close-up excludes both skates. Keep the continuous underlying
    # leg motion when no part of the shoe enters the sensor.
    p['csk_affected']=gaussian_filter1d(maximum_filter1d(in_frame.astype(float),size=7,axis=0),1.4,axis=0)
    ii=np.flatnonzero((src>=118.40)&(src<=119.10))
    phase=np.minimum((src[ii]-118.40)/.14,(119.10-src[ii])/.14).clip(0,1)
    phase=phase**2*(3-2*phase)
    blend=T(phase[:,None])
    sec=p['csk_sample_times'][ii,f];state=m.ref.at(sec)
    ratio=project.ratio;hip=T((state['P']+np.einsum('nij,j->ni',state['Q'],p['csk_bones'][0,f]))*ratio)
    anchor=T(p['csk_anchor'][f]);reach=float(np.linalg.norm(p['csk_bones'][1:,f]*ratio,axis=-1).sum())
    O=T(p['csk_origin'][ii,f]);R=T(p['csk_rotation'][ii,f])
    centre=T(m.camera.midpoint['centre'][ii]*m.camera.scale*ratio)
    ray=unit(O-centre)
    closest=O+ray*((hip-O-rotate(R,anchor))*ray).sum(-1,keepdim=True)
    seed=O+blend*(closest-O)
    gear=m.ref.binding.packet()
    cuff=m.ref.binding.deform(gear['upper'][m.collar],m.ref.binding.rigid_upper_shape[None])[0,f].mean(0)
    line=gear['edges'].mean(0)[::4]
    local=T(np.vstack((cuff,m.ends[0],m.tip,line[0],m.ends[1],line))*ratio)
    def camera(o,r):
        return project.proj((o[:,None]+rotate(r[:,None],local))/ratio,ii)
    row=T(p['native_after'][ii,f,:len(local)])-camera(O,R)
    xy=T(pixels[ii,f]);w=T(marked[ii,f])
    translation=torch.nn.Parameter(torch.zeros_like(O));omega=torch.nn.Parameter(torch.zeros_like(O))
    optimizer=torch.optim.Adam([translation,omega],lr=.035)
    def pose():
        r=matrix(qexp(omega*blend))@R
        requested=seed+.12*translation*blend
        v=requested+rotate(r,anchor)-hip
        d=v.norm(dim=-1,keepdim=True)
        o=hip+v*(reach/d.clamp_min(1.e-6)).clamp(max=1)-rotate(r,anchor)
        return o,r,d,camera(o,r)+row
    for step in range(150):
        optimizer.zero_grad()
        o,r,d,uv=pose()
        steel=trace_error(uv[:,None,5:],xy[:,None,4:])[:,0]
        data=(robust(uv[:,:4]-xy[:,:4],6).sum(-1)*w[:,:4]*T([2,6,11,11])).sum(1)
        data+=(robust(steel,5)*w[:,4:]*12).sum(1)
        depth=((o-closest)*ray).sum(-1)
        prior=(depth.square()*T(phase)).mean()*1500+translation.square().mean()*8+omega.square().mean()*30
        smooth=o.diff(n=2,dim=0).square().sum(-1).mean()*52000+omega.diff(n=2,dim=0).square().mean()*800
        loss=data.mean()+prior+smooth+(d-reach).clamp_min(0).square().mean()*50000
        loss.backward();optimizer.step()
        if step==96:optimizer.param_groups[0]['lr']=.012
    o,r,_,_=pose()
    # Leave both ends exactly on the surrounding trajectory.
    p['csk_origin'][ii,f]+=(o.detach().cpu().numpy()-p['csk_origin'][ii,f])*phase[:,None]
    p['csk_rotation'][ii,f]=r.detach().cpu().numpy()
    np.savez_compressed(path,**p)


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--use-rendered-residuals',action='store_true',help='Use the completed first-pass native raster pair to weight the original shoe outline')
    cfg=cli.parse_args()
    if cfg.use_rendered_residuals:register_material_feedback()
    feet()
    refine_extended_leg()
    from visual_body_controls import body
    body()
    assemble()
