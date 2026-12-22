"""Estimate one attached skate transform per foot from the photographed shell and steel."""
import numpy as np
import json
import torch
from scipy.spatial import ConvexHull
from runner_image_review import WORK, ROOT, OBS
from runner_shell_bounds import directions, shell_vertices
from runner_material_ik import observations
from joint_source_objective import tensor as T
from motion_overlay import moving_projection
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference


def robust(x,s):
    return 2*s*s*(torch.sqrt(1+(x/s).square())-1)


def weighted(error, weight):
    return (error*weight).sum()/weight.sum().clamp_min(1)


def foot_objective(ref,cam,curve,parent,mode,project):
    """Return factors that consume the current leg FK. There are no independent shoe coordinates."""
    ref=absolute_reference(ref,curve)
    gear=ref.binding.packet()
    shell,hard=shell_vertices(gear)
    rails=gear['edges'].mean(axis=0)[::5]
    ring=gear['upper'][:len(gear['xs'])*6].reshape(-1,6,3)
    sole_loop=np.concatenate([ring[:,0],ring[::-1,1],ring[:1,0]])-[0,0,gear['parameters'].sole_thickness_m]
    local=np.vstack((shell,hard,rails.reshape(-1,3),sole_loop,gear['upper'][np.unique(gear['collar'])].mean(0)))
    ns=len(shell); nh=ns+len(hard);ne=len(rails)
    pts=mode['pts'];n=len(pts);ratio=ref.binding.ratio
    source_xy,source_w=observations(n)
    paired_xy,paired_w=observations(n,'paired_native_edges.npz')
    with np.load(WORK/'source_steel.npz') as z:
        measured=z['uv']
        np.testing.assert_array_equal(z['pts'],pts)
    marks=np.zeros((n,2,12,2))
    metal=np.zeros(marks.shape[:-1]);sole=np.zeros_like(metal)
    for review in ('fresh','confirm','witness'):
        for row in json.loads((ROOT/f'{parent.name}_{review}_readings.json').read_text(encoding='utf8'))['rows']:
            if row['kind'] not in ('steel','sole','tip'):
                continue
            i=np.searchsorted(pts,row['pts']);f=row['foot']
            assert pts[i]==row['pts']
            xy=np.asarray(row['source_uv']).reshape(-1,2)
            marks[i,f,:len(xy)]=xy
            (sole if row['kind']=='sole' else metal)[i,f,:len(xy)]=1
    trace=T(marks);trace_metal=T(metal);trace_sole=T(sole)
    # Source-only band readings, corroborated lines, and scored original manual marks.
    # Shared line samples are averaged within each foot and exposure.
    points=T(np.nan_to_num(np.concatenate([measured,paired_xy,source_xy],axis=2)))
    point_w=T(np.concatenate([2*np.isfinite(measured).all(-1),2*paired_w,.55*source_w],axis=2))
    with np.load(ROOT/'original_boot_envelopes.npz') as z:
        edge=z['height'];w=z['weight']
    with np.load(ROOT/(parent.name+'_source_sides.npz')) as z:
        sides=z['assigned']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        outline=z['region'];valid=z['boundary_valid'] & z['visible'][:,:,None] & (z['role']==1)[:,:,None]
        partial=z['partial_boundary'] | (z['source_pair_overlap'][:,None]>.12)
    out=np.where(valid[...,None],outline@directions.T,-1.e6).max(2)
    ok=(out>-1.e5)&(out>=(np.nan_to_num(outline)@directions.T).max(2)-2)
    border=T(np.where(ok,out,0));border_w=T(ok)
    extent=np.zeros_like(edge);importance=np.zeros_like(w)
    for donor in range(2):
        for f in range(2):
            take=sides[:,donor]==f
            extent[take,f]=edge[take,donor]
            importance[take,f]=w[take,donor]
    extent=T(extent);importance=T(importance);partial=T(partial)
    with np.load(ROOT/'observed_collar_cap.npz') as z:
        cuff=T(np.nan_to_num(z['cuff']));cw=T(z['weight']*np.isfinite(z['cuff']).all(-1))
    with np.load(OBS/'body_track_source.npz') as z:
        order=np.argsort(z['model_joint_ids'],axis=1)
        source=np.take_along_axis(z['uv'],order[:,:,None],axis=1)[:,15:17]
        ok_ank=np.take_along_axis(z['use'],order,axis=1)[:,15:17]&np.isfinite(source).all(-1)
        swap=mode['source_leg_identity'][:,1]>.5
        ankle_target=T(np.nan_to_num(np.where(swap[:,None,None],source[:,::-1],source)))
        ankle_weight=T(np.where(swap[:,None],ok_ank[:,::-1],ok_ank))
    def pix(x,sl):
        return project.proj((x/ratio).reshape(len(x),-1,3),sl).reshape(*x.shape[:-1],2)
    fk=fk_state(ref,ref.at(ref.times),np.zeros((n,69)))
    ankle_world=(fk['Q'][:,None]@fk['frames'][:,[7,8]])
    mount=T(ankle_world.swapaxes(-1,-2)@fk['R'])
    anchor=T(np.einsum('nfji,nfj->nfi',fk['R'],fk['native_world'][:,[7,8]]-fk['O'])*ratio)
    correction=[]
    for ii in np.array_split(np.arange(n),(n+47)//48):
        times=ref.times[ii,None]+cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)
        state=fk_state(ref,ref.at(times.ravel()),np.zeros((times.size,69)))
        a=ref.binding.deformation(state['native'],state['frames'],skate_relative_R=state['skate_relative_R'])
        vertices=state['O'][:,:,None]+np.einsum('nfij,vj->nfvi',state['R'],local)
        vertices[:,:,:ns]=state['O'][:,:,None]+np.einsum('nfij,nfvj->nfvi',state['R'],ref.binding.deform(shell,a))
        uv=moving_projection(cam,vertices.reshape(len(ii),5,-1,3),ii)['uv'].reshape(len(ii),2,len(local),2)
        mid=T(vertices[2::5]*ratio)
        correction.append(T(uv)-pix(mid,slice(ii[0],ii[-1]+1)))
    corr=torch.cat(correction)
    shape=np.broadcast_to(local,(2,len(local),3)).copy()
    shape[:,:ns]=ref.binding.deform(shell,ref.binding.rigid_upper_shape[None])[0]
    static=T(shape*ratio)
    contact_points=np.vstack([g['points'] for g in gear['template']['contact_point_groups'] if g['semantic'] in ('toe_pick','runner')])
    hull=T(contact_points[ConvexHull(contact_points).vertices]*ratio)
    on=T(mode['conditional_foot']);direct=T(directions)
    def equipment(J,R,sl):
        rr=R[:,[7,8]]@mount[sl]
        O=J[:,[7,8]]-(rr@anchor[sl,...,None]).squeeze(-1)
        return O,rr
    def loss(J,R,uv_body,sl):
        a,b=sl.start,sl.stop
        O,rr=equipment(J,R,sl)
        xyz=O[:,:,None]+(rr[:,:,None]@static[...,None]).squeeze(-1)
        uv=pix(xyz,sl)+corr[sl]
        heights=uv[:,:,:nh]@direct.T
        upper=heights[:,:,:ns].amax(2);both=heights.amax(2)
        err=(extent[sl]-both).clamp_min(0)-(upper-extent[sl]).clamp_min(0)
        boot=weighted(robust(err,5),importance[sl])
        old=both-border[sl]
        old=torch.where(partial[sl,:,None]>0,old.clamp_max(0),old)
        outline_loss=weighted(robust(old,5),border_w[sl])
        rail=uv[:,:,nh:nh+ne]
        v=rail.diff(dim=2);pt=rail[:,:,:-1]
        off=points[sl,:,:,None]-pt[:,:,None]
        h=((off*v[:,:,None]).sum(-1)/v.square().sum(-1)[:,:,None].clamp_min(1e-6)).clamp(0,1)
        gap=(off-h[...,None]*v[:,:,None]).square().sum(-1).min(-1).values
        line=weighted(18*(torch.sqrt(1+gap/9)-1),point_w[sl])
        off=trace[sl,:,:,None]-pt[:,:,None]
        h=((off*v[:,:,None]).sum(-1)/v.square().sum(-1)[:,:,None].clamp_min(1e-6)).clamp(0,1)
        traced=(off-h[...,None]*v[:,:,None]).square().sum(-1).min(-1).values
        line+=1.8*weighted(18*(torch.sqrt(1+traced/9)-1),trace_metal[sl])
        sole_uv=uv[:,:,nh+ne:-1]
        start=sole_uv[:,:,:-1];vsole=sole_uv.diff(dim=2)
        offset=trace[sl,:,:,None]-start[:,:,None]
        u=((offset*vsole[:,:,None]).sum(-1)/vsole.square().sum(-1)[:,:,None].clamp_min(1e-6)).clamp(0,1)
        near=(offset-u[...,None]*vsole[:,:,None]).square().sum(-1).min(-1).values
        boot+=.5*weighted(18*(torch.sqrt(1+near/9)-1),trace_sole[sl])
        cuff_loss=weighted(robust(uv[:,:,-1]-cuff[sl],5).sum(-1),cw[sl])
        ankle_loss=weighted(robust(uv_body[:,15:17]-ankle_target[sl],5).sum(-1),ankle_weight[sl])
        zz=O[:,:,2]+(rr[:,:,2]@hull.T).amin(2)
        solid=xyz[:,:,:nh,2].amin(2)
        ground=weighted((zz*1000).square(),on[sl])+((-torch.minimum(zz,solid)).clamp_min(0)*1000).square().mean()
        site=(rr[:,:,2]@hull.T).argmin(2);point=hull[site[1:-1]]
        vsteel=(O[2:]-O[:-2]+((rr[2:]-rr[:-2])@point[...,None]).squeeze(-1))/.04
        forward=rr[1:-1,:,:2,0];normal=forward.flip(-1)*T([-1,1])
        side=(vsteel[:,:,:2]*normal).sum(-1)/normal.norm(dim=-1).clamp_min(.1)
        glide=on[a:b-2]*on[a+1:b-1]*on[a+2:b]
        slip=weighted(robust(side,.8),glide)
        return dict(shell=boot,outline=outline_loss,steel=line,cuff=cuff_loss,ankle=ankle_loss,
                    ground=ground,slip=slip),O,rr
    return loss
