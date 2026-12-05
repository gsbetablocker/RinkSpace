"""Carry the original mass height through an articulated source-image correction."""
import numpy as np
from .action_clip_input import _sha256
from .programme_seed import write_packet,log
from .programme_world_motion import ProgrammeMotion


def build(reference,first_pts,last_pts,cache):
    digest=_sha256(reference)
    if cache.exists():
        with np.load(cache) as z:
            if (str(z['mass_height_reference_sha256'])==digest and
                np.array_equal(z['mass_height_pts'][[0,-1]],[first_pts,last_pts])):
                return dict(z)
    model=ProgrammeMotion(reference)
    # Vertical motion is independent of the horizontal translation constraint.
    packet=(model.packet if 'mass_height_pts' in model.packet else
            {k:v for k,v in model.packet.items() if not k.startswith('mass_plane_')})
    ref=ProgrammeMotion(packet);step=np.gcd.reduce(np.diff(packet['pts']))//4
    clock=np.arange(first_pts,last_pts+1,step)
    if clock[-1]!=last_pts:raise ValueError('Height span must end on an actual exposure')
    extra=packet.get('contact_curve_pts',np.array([],int))
    clock=np.union1d(clock,extra[(extra>=first_pts)&(extra<=last_pts)])
    times=clock*float(packet['time_base'][0])/packet['time_base'][1]
    z=[];v=[];acc=[]
    for start in range(0,len(times),256):
        h,u=ref.com_height_velocity(times[start:start+256]);z.extend(h);v.extend(u)
    for start in range(0,len(times)-1,128):
        ids=np.arange(start,min(start+128,len(times)-1));dt=np.diff(times)[ids]
        sides=times[ids,None]+dt[:,None]*[1e-7,1-1e-7]
        acc.extend(ref.com_acceleration(sides.ravel())[:,2].reshape(-1,2))
    data=dict(mass_height_pts=clock,mass_height_position_m=np.asarray(z),mass_height_velocity_m_s=np.asarray(v),
              mass_height_acceleration_m_s2=np.asarray(acc),mass_height_reference_sha256=digest)
    write_packet(cache,**data);return data


def attach(out,path,reference,cache,first_pts,last_pts,version):
    data=build(reference,first_pts,last_pts,cache);model=ProgrammeMotion(path);p=dict(model.packet)
    p.update(data);parent=ProgrammeMotion(reference)
    ix=np.searchsorted(p['pts'],p['contact_curve_pts'][len(p['contact_curve_pts'])//2])
    sign=np.where((p['local_quaternion'][ix]*parent.packet['local_quaternion'][ix]).sum(-1)<0,-1.,1.)
    p['local_quaternion']=p['local_quaternion']*sign[None,:,None]
    synchronize_native_root(p)
    result=path.with_name(version+'.npz');write_packet(result,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:write_packet(result.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'continuous_vertical_mass_after_source_refit',path=str(result),reference=_sha256(reference),parent=_sha256(path))
    return result


def synchronize_native_root(packet):
    """Store the same native pelvis consumed by source replay and SMPL-X baking."""
    model=ProgrammeMotion(packet)
    pelvis=np.concatenate([model.xyz(model.times[k:k+256]) for k in range(0,len(model.times),256)])
    if 'fixed_pose_from_pts' in packet:
        held=np.searchsorted(packet['pts'],int(packet['fixed_pose_from_pts']))
        # The last constrained height can coincide with the first held
        # exposure. A changed mass offset must move the entire plateau with it.
        pelvis[held:]=pelvis[held]
    packet['pelvis_world_m']=pelvis
    if 'mass_height_pts' in packet:
        ids=np.searchsorted(packet['pts'],packet['mass_height_pts'][[0,-1]])
        if not np.array_equal(packet['pts'][ids],packet['mass_height_pts'][[0,-1]]):
            raise ValueError('The two mass-height joins must be native exposures')
        bare=ProgrammeMotion({k:v for k,v in packet.items() if not k.startswith('mass_height_')})
        _,speed=bare.com_height_velocity(bare.times[ids])
        tangent=packet.get('pelvis_velocity_offset_m_s',np.zeros_like(pelvis)).copy()
        tangent[ids,2]+=packet['mass_height_velocity_m_s'][[0,-1]]-speed
        packet['pelvis_velocity_offset_m_s']=tangent

