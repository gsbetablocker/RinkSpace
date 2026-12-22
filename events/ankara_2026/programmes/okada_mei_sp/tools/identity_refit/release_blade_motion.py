"""Fit the free blade's velocity through the transition from flight to opening."""
from pathlib import Path
import shutil
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from jump_exit_refit import EXITS, fade, continuous_quats
from joint_source_objective import tensor as T, qexp, matrix
from visual_body_controls import rotate
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK, read_json, write, digest

SOURCE = WORK / 'jump_release'
OUT = WORK / 'jump_skate_release'


def fit_blade(m, parent, case, old, quaternion, slopes):
    name, first, last, landing, extended = case
    dt = .0025
    end = landing + .035
    knots = np.linspace(first, end, round((end-first)/.013)+1)
    t = np.arange(round((first-.04)/dt), round((end+.04)/dt)+1)*dt
    source = m(t, surface=False)
    previous = parent(t, surface=False)
    root = T(source['root_rotation'])
    hip = T(source['native22_m'][:,1])
    base = T(source['body_local_rotation'][:,[0,3,6]])
    rest = m.ref.body.J*m.ref.body.scale*m.ref.binding.ratio
    b1,b2 = T(rest[4]-rest[1]),T(rest[7]-rest[4])
    shoe = root@base[:,0]@base[:,1]@base[:,2]
    mid = T(source['blade_centerline_m'][:,0,40])
    local_lever = rotate(shoe.transpose(-1,-2),mid-T(source['native22_m'][:,7]))
    index = np.abs(t[:,None]-m.pts[None]/12800).argmin(1)
    camera = T(m.camera.midpoint['values'][index,13:16]*m.camera.scale*m.ref.binding.ratio)
    ray = torch.nn.functional.normalize(mid-camera,dim=-1)
    def material(s):
        return np.concatenate([s['blade_centerline_m'][:,0,::15],s['shoe_nodes_m'][:,0]],axis=1)
    local_markers=rotate(shoe[:,None].transpose(-1,-2),T(material(source))-T(source['native22_m'][:,7,None]))
    original=T(material(previous))
    source_rays=torch.nn.functional.normalize(original-camera[:,None],dim=-1)
    optical_weight=T(fade((landing+.017-t)/.035))[:,None,None]
    basis_curve = CubicSpline(knots,np.eye(len(knots)),bc_type='clamped')
    def basis(stamps):
        envelope=fade((stamps-first)/.025)*fade((end-stamps)/.019)
        return T(basis_curve(np.clip(stamps,first,end))*envelope[:,None])
    B = basis(t)
    ctrl = torch.nn.Parameter(T(np.zeros((len(knots),7))))
    opt = torch.optim.Adam([ctrl],lr=.009)
    def corrected(local,Q,ga,d):
        thigh=local[:,0]@matrix(qexp(d[:,:3]))
        x=d[:,3:4]
        knee=local[:,1]@matrix(qexp(torch.cat([x,0*x,0*x],1)))
        body=Q@thigh
        orientation=ga@matrix(qexp(d[:,4:7]))
        ankle=(body@knee).transpose(-1,-2)@orientation
        return torch.stack([thigh,knee,ankle],1),rotate(body,b1+rotate(knee,b2)),orientation
    # Optimise the same rigid material point at all offsets of the 50-Hz
    # source clock. Register heel, toe and the shoe nodes to their original
    # camera rays while fitting the free ankle and keeping the support leg fixed.
    footprint=round(.02/dt)
    for i in range(450):
        delta=B@ctrl
        _,leg,orientation=corrected(base,root,shoe,delta)
        p=hip+leg+rotate(orientation,local_lever)
        markers=(hip+leg)[:,None]+rotate(orientation[:,None],local_markers)
        delta_image=markers-original
        image_error=delta_image-source_rays*(delta_image*source_rays).sum(-1,keepdim=True)
        v=(p[footprint:]-p[:-footprint])/.02
        a=v[:-footprint];b=v[footprint:]
        dot=(a*b).sum(1);norm=a.norm(dim=1)*b.norm(dim=1)
        speed=torch.minimum(a.norm(dim=1),b.norm(dim=1))
        weight=torch.clamp((speed-.22)/.21,0,1)
        reversal=(torch.relu(.30*norm-dot)/(norm+.6))*weight
        shift=p-mid
        transverse=shift-ray*(shift*ray).sum(1,keepdim=True)
        change=(a-b).norm(dim=1)
        loss=130*reversal.square().mean()+40*reversal.max().square()
        loss+=.035*change.square().mean()+.12*torch.relu(change-3.6).square().mean()
        loss+=450*transverse.square().mean()+30*shift.square().mean()
        loss+=85000*(optical_weight*image_error.square()).mean()
        loss+=20*delta.square().mean()+45*(ctrl[1:]-ctrl[:-1]).square().mean()
        loss+=28*(ctrl[2:]-2*ctrl[1:-1]+ctrl[:-2]).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if i in (205,330,405):
            for pg in opt.param_groups:pg['lr']*=.4
    t_abs=np.unique(np.round(np.r_[old+m.start,np.arange(np.ceil(first*800),np.floor(end*800)+1)/800],10))
    rel=t_abs-m.start
    spline=CubicSpline(old,quaternion,bc_type=((1,slopes[0]),(1,slopes[1])))
    q=spline(rel)
    ix=np.flatnonzero((t_abs>first+1e-8)&(t_abs<end-1e-8))
    s=m(t_abs[ix],surface=False)
    loc=T(s['body_local_rotation'][:,[0,3,6]]);Q=T(s['root_rotation'])
    ga=Q@loc[:,0]@loc[:,1]@loc[:,2]
    v=corrected(loc,Q,ga,basis(t_abs[ix])@ctrl.detach())[0]
    new=continuous_quats(v.detach().cpu().numpy())
    q[ix,:3]=new*np.where((new*q[ix,:3]).sum(-1)>=0,1.,-1.)[...,None]
    print(name,'minimum velocity cosine',float((dot/(norm+1e-8))[speed>.5].min().detach()),
          'peak transverse change cm',float(100*transverse.norm(dim=1).max().detach()),flush=True)
    return rel,q


def run():
    OUT.mkdir(exist_ok=True)
    m=ProgrammeMotion(SOURCE);parent=ProgrammeMotion(WORK/'four_jumps');times=[];quats=[];offsets=[0]
    with np.load(SOURCE/'candidate.npz') as z:
        slopes=z['csk_exit_quat_d1']
        for i,case in enumerate(EXITS):
            a,b=z['csk_exit_offsets'][i:i+2]
            t,q=fit_blade(m,parent,case,z['csk_exit_seconds'][a:b],z['csk_exit_quat'][a:b],slopes[i])
            times.extend(t);quats.extend(q);offsets.append(len(times))
    note=read_json(SOURCE/'fit_summary.json')
    note['jump_exit_refit'].update(velocity_method=digest(Path(__file__)),velocity_parent=digest(SOURCE/'candidate.npz'))
    doc=read_json(SOURCE/'source.json');doc['single_programme_joint_trajectory']=note
    write(OUT/'source.json',doc);write(OUT/'fit_summary.json',note)
    for name in ('candidate','trajectory'):
        with np.load(SOURCE/(name+'.npz')) as z:packet=dict(z)
        packet.update(csk_exit_seconds=times,csk_exit_quat=quats,csk_exit_offsets=offsets)
        packet['source_evidence_sha256' if name=='candidate' else 'candidate_sha256']=digest(OUT/('source.json' if name=='candidate' else 'candidate.npz'))
        pending=OUT/(name+'.pending.npz')
        np.savez_compressed(pending,**packet);pending.replace(OUT/(name+'.npz'))
    for name in ('modes.npz','visible_observations.npz','QUERY_POSE.cmd'):
        shutil.copyfile(SOURCE/name,OUT/name)


if __name__=='__main__':
    run()
