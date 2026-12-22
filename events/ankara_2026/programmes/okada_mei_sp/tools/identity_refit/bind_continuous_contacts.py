"""Sample the rigid boot targets at the camera row where each skate was filmed."""
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from query_single_motion import ProgrammeMotion
from runner_leg_contact import leg_geometry,unit
from finish_crossing_tracks import transition,WINDOWS
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.programme_joint_limits import authored_bases
from motion_overlay import moving_projection

def sample_mount(base):
    m=ProgrammeMotion(base);b=BladeTrajectory(base/'trajectory.npz')
    src=m.pts/12800.;origin=[];rot=[];clock=[];poles=[]
    with np.load(base/'visible_observations.npz') as z:affected=z['affected'].astype(float)
    for a,c in WINDOWS:affected[(src>=a)&(src<=c),0]=1
    affected=gaussian_filter1d(maximum_filter1d(affected,size=9,axis=0),2.,axis=0)
    geo=m.ref.binding.packet();line=geo['edges'].mean(0)
    axis=authored_bases(m.ref.body.J)[:2,:,0]
    for ii in np.array_split(np.arange(len(src)),(len(src)+127)//128):
        tau=m.camera.readout_times(ii)
        five=np.clip(src[ii,None]+tau[:,None]*np.linspace(-.5,.5,5),*b.domain)
        s=b(five.ravel())
        centre=s['origin_m']+np.einsum('nfij,j->nfi',s['boot_rotation'],line[len(line)//2]*b.ratio)
        uv=moving_projection(m.camera,centre.reshape(len(ii),5,2,3)/b.ratio,ii)['uv']
        t=np.clip(src[ii,None]+tau[:,None]*(np.clip(uv[:,:,1],0,1079)/1079.-.5),*b.domain)
        clock.append(t-b.source_origin)
        O=[];R=[]
        for f in (0,1):
            sf=b(t[:,f]);O.append(sf['origin_m'][:,f]);R.append(sf['boot_rotation'][:,f])
        origin.append(np.stack(O,axis=1));rot.append(np.stack(R,axis=1))
        (h,k,a),(_,gk,_)=leg_geometry(b,src[ii]);d=unit(a-h)
        v=k-h-d*((k-h)*d).sum(-1,keepdims=True)
        forward=unit(-np.cross(np.einsum('nfij,fj->nfi',gk,axis),d))
        w=transition(np.linalg.norm(v,axis=-1)/.035)[...,None]
        poles.append(unit(w*unit(v)+(1-w)*forward))
    with np.load(base/'modes.npz') as z:support=z['conditional_foot'].copy()
    support[src<=23.96]=True
    relative=b.relative.evaluate([src[0]-b.source_origin])['rotations'][0]
    csk=dict(seconds=src-b.source_origin,sample_times=np.concatenate(clock),support=support,affected=affected,
             pole=gaussian_filter1d(np.concatenate(poles),1.,axis=0),origin=np.concatenate(origin),rotation=np.concatenate(rot),
             bones=b.bones,anchor=b.ankle_in_shoe*b.ratio,mount=b.attachment@relative,ratio=np.array(b.ratio))
    return {'csk_'+k:v for k,v in csk.items()}
