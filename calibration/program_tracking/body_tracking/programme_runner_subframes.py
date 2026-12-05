"""Resolve rapid rocker reversals on the actual continuous quaternion and mass curves."""
import numpy as np
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_held_pose import ease
from .programme_mass_height import synchronize_native_root
from .programme_seed import log,write_packet
from .programme_world_motion import ProgrammeMotion,quat_matrices
from .programme_world_player import equipment


def refine(out,path,stance_file,trace,version,*,reg=None,source=None,glides=False,config=None,
           source_window=None):
    import torch
    from pytorch3d.transforms import axis_angle_to_quaternion,quaternion_raw_multiply,quaternion_to_matrix
    m=ProgrammeMotion(path);p=m.packet;t=m.times;nodes=[1,2,4,5,7,8];clock=p['pts'];n=len(t)
    dt=float(np.median(np.diff(t)))
    if not np.allclose(np.diff(t),dt):raise ValueError('Runner repair needs a uniform native clock')
    if source is not None or glides:
        if config is None or config['source_sha256']!=str(p['source_sha256']):raise ValueError('Missing programme action settings')
    with np.load(trace) as tape,np.load(stance_file) as st:
        if str(tape['parameter_sha256'])!=_sha256(path) or str(st['source_sha256'])!=str(p['source_sha256']):
            raise ValueError('Unbound rocker diagnostics')
        u=tape['pts']/float(p['time_base'][1])*float(p['time_base'][0]);h=tape['h']
        side=tape['side'];strength=tape['weight'];native=np.rint((u-t[0])/dt).astype(int)
        gap=h[np.arange(len(u)),side]
        loose=(strength>.96)&((gap>.0028)|(gap<-.001))
        floor=h.min(1)<-.0018
        bad=np.zeros(n,bool);bad[native[loose|floor]]=True
        weight_native=st['weight']
        active=np.flatnonzero(st['scope']>1.e-8)
    q=p['local_quaternion'][:,nodes];local=quat_matrices(q)
    omega=Rotation.from_matrix((local[:-1].swapaxes(-1,-2)@local[1:]).reshape(-1,3,3)).as_rotvec().reshape(n-1,6,3)
    angular=np.rad2deg(np.linalg.norm(np.diff(omega,axis=0),axis=-1))
    bad[1:-1]|=angular.max(1)>8.6
    if source is not None:
        import json
        for row in json.loads(source.read_text(encoding='utf8'))['samples']:
            if row['role']=='fit':bad|=abs(t-row['source_s'])<.105
    if glides:
        from .programme_runner_film import glide_windows
        for a,b,s in glide_windows(reg,config):bad|=(t>=a-.14)&(t<=b+.14)
    gain=gaussian_filter1d(maximum_filter1d(bad.astype(float),15),2.1)
    gain*=ease((t-t[max(0,active[0]-1)])/.12)*ease((t[min(n-1,active[-1]+1)]-t)/.12)
    if source_window is not None:
        a,b=source_window
        if not t[0]<=a<b<=t[-1]:raise ValueError('Local runner window is outside source clock')
        gain*=ease((t-a)/.12)*ease((b-t)/.12)
    ids=np.flatnonzero(maximum_filter1d(gain,7)[native]>.00001);u=u[ids];side=side[ids];strength=strength[ids]
    left=np.floor((u-t[0])/dt+1e-7).astype(int).clip(0,n-2);fraction=(u-t[left])/(t[left+1]-t[left])
    def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    def I(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
    def mv(a,v):return (a@v[...,None])[...,0]
    jj=[];rr=[];gg=[];raw=[];sk=[]
    for k in range(0,len(u),160):
        sec=u[k:k+160];s=m(sec)
        jj.extend(s['joints']);rr.extend(s['rotations']);gg.extend(s['skates']);raw.extend(m.rot(sec)[:,nodes]);sk.extend(s['joints'][:,[7,8],None]+np.einsum('nsij,skj->nski',s['rotations'][:,[7,8]],equipment(p)[:,:14]))
    j,r,g,shell=map(np.asarray,(jj,rr,gg,sk));root=j[:,0]
    origin=T(j-root[:,None]);r0=T(r);raw=T(np.asarray(raw));g0=T(g-root[:,None,None])
    rest=T(p['rest']);mount=T(p['mount_local_m']);leather=T(equipment(p)[:,:14])
    off=T(p['mass_offsets']);mass=T(p['mass_fraction']);z0=T(root[:,2,None]);toe=T(r[:,[7,8]].swapaxes(-1,-2)@r[:,[10,11]])
    Q=T(q);l=I(left);v=T(fraction[:,None,None]);gain_t=T(gain[:,None,None])
    selected=I(np.where(maximum_filter1d(gain,5)[1:-1]>.00001)[0])
    def hermite(qv):
        grad=torch.cat([(qv[1:2]-qv[:1]),(qv[2:]-qv[:-2])*.5,(qv[-1:]-qv[-2:-1])])
        grad=grad-qv*(qv*grad).sum(-1,keepdim=True)
        return (1-3*v*v+2*v**3)*qv[l]+(3*v*v-2*v**3)*qv[l+1]+v*(1-v)**2*grad[l]+v*v*(v-1)*grad[l+1]
    orig=hermite(Q).detach();base_q=Q[:,:,[3,0,1,2]]
    def posed(d):
        delta=axis_angle_to_quaternion(d*gain_t)
        nn=quaternion_raw_multiply(base_q,delta)
        mid=raw+hermite(nn[:,:,[1,2,3,0]])-orig
        mlocal=quaternion_to_matrix(mid[:,:,[3,0,1,2]])
        pos={};rot={}
        for k,bone in enumerate([*nodes,10,11]):
            par=p['parents'][bone];pr=rot.get(par,r0[:,par])
            pos[bone]=pos.get(par,origin[:,par])+mv(pr,rest[bone]-rest[par])
            rot[bone]=pr@(mlocal[:,k] if k<6 else toe[:,k-6])
        dc=0.
        for k,bone in enumerate(p['mass_ids']):
            if bone in pos:dc=dc+mass[k]*(pos[bone]-origin[:,bone]+mv(rot[bone]-r0[:,bone],off[k]))
        ankle=torch.stack([pos[7],pos[8]],1)-dc[:,None];r_ankle=torch.stack([rot[7],rot[8]],1)
        return nn,ankle[:,:,None]+mv(r_ankle[:,:,None],mount),ankle[:,:,None]+mv(r_ankle[:,:,None],leather),torch.stack([pos[4],pos[5]],1)-dc[:,None]
    weights=weight_native[left]*(1-fraction[:,None])+weight_native[left+1]*fraction[:,None]
    stance=T(np.clip((weights-.5)/.48,0,1));raw_min=np.minimum(g[:,:,3:,2].min(2),shell[:,:,:,2].min(2))
    hold=T(np.clip((.020-raw_min)/.018,0,1))*(1-stance)
    floor_prior=T(raw_min.clip(.0003,None))
    d=torch.nn.Parameter(torch.zeros((n,6,3),device='cuda'))
    film=None
    if source is not None:
        from .programme_runner_film import FilmFit
        film=FilmFit(m,path,u,g,reg,source,config)
    if glides:
        from .programme_runner_film import GlideFit
        film=GlideFit(m,path,u,g,root,reg,config)
    variables=[d] if film is None else [d,film.w]
    opt=torch.optim.Adam(variables,lr=.0035)
    def loss_value():
        nq,gear,skin,knee=posed(d);height=gear[:,:,3:,2].amin(2)+z0;soles=skin[:,:,:,2].amin(2)+z0;low=torch.minimum(height,soles)
        ice=stance*(height-.00075);leak=torch.relu(-.00055-low);held=hold*(low-floor_prior)
        # Quaternion chordal acceleration agrees with angular acceleration locally;
        # log(relative rotations) scales continuously across changes of facing.
        mat=quaternion_to_matrix(nq);rot=mat[:-1].transpose(-1,-2)@mat[1:]
        turn=rot[selected].transpose(-1,-2)@rot[selected+1]
        vector=torch.stack([turn[:,:,2,1]-turn[:,:,1,2],turn[:,:,0,2]-turn[:,:,2,0],turn[:,:,1,0]-turn[:,:,0,1]],dim=-1)*.5
        ang=torch.atan2(vector.norm(dim=2),.5*(turn.diagonal(dim1=-2,dim2=-1).sum(-1)-1))
        smooth=(torch.relu(ang-.118)/.040).square().mean()+1.4*(torch.relu(ang-.145).flatten().topk(18).values/.021).square().mean()
        floor=(ice/.0012).square().mean()+.42*(ice.abs().flatten().topk(30).values/.0018).square().mean()+.9*(leak.flatten().topk(25).values/.0012).square().mean()+.5*(held/.003).square().mean()
        move=gear-g0
        anchor=.32*(move/.012).square().mean()+.24*((knee-origin[:,[4,5]])/.016).square().mean()+.14*(gain_t*d/.11).square().mean()
        return smooth+floor+anchor+(0. if film is None else film.loss(move))
    for it in range(290 if film is None else 440):
        opt.zero_grad(set_to_none=True);loss=loss_value();loss.backward();opt.step()
        if it in ((150,235) if film is None else (250,360)):
            for group in opt.param_groups:group['lr']*=.40
    # A full-batch line search resolves alternating toe/tail minima without a
    # per-frame choice of optimizer stopping time.
    polish=torch.optim.LBFGS(variables,lr=.6,max_iter=32,history_size=8,line_search_fn='strong_wolfe')
    def closure():
        polish.zero_grad(set_to_none=True);val=loss_value();val.backward();return val
    polish.step(closure)
    with torch.no_grad():new=posed(d)[0].cpu().numpy()[:,:,[1,2,3,0]]
    rows=np.flatnonzero(gain>1e-9);full=p['local_quaternion'].copy()
    if film is not None:
        film.store(p)
        if source is not None:
            p['turn_landing_film_sha256']=_sha256(source)
            p['turn_landing_neighbours_sha256']=_sha256(reg.parent/config['turn_land_neighbours'])
            p['step_fragments_sha256']=_sha256(reg.parent/config['fragment_file'])
    full[np.ix_(rows,nodes)]=new[rows];p['local_quaternion']=full
    original_root=p['pelvis_world_m'].copy()
    original_tangent=p.get('pelvis_velocity_offset_m_s')
    synchronize_native_root(p)
    if source_window is not None:
        outside=(t<a)|(t>b)
        p['pelvis_world_m'][outside]=original_root[outside]
        if original_tangent is not None:p['pelvis_velocity_offset_m_s'][outside]=original_tangent[outside]
    dest=path.with_name(version+'.npz');write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as data:write_packet(dest.with_name(version+'_phase.npz'),**dict(data))
    log(out,'continuous_runner_and_joint_solve',path=str(dest),parent=_sha256(path),film_clock_samples=len(ids),native_changes=len(rows))
    return dest

