"""Fit a visible hand resting on clothing to its native finger tracks and torso depth."""
import json
from types import SimpleNamespace

import numpy as np

from .action_clip_input import _sha256
from .body_prior import SMPLX_MODEL
from .programme_anatomy import skin_assignment
from .programme_pivot_motion import ease
from .programme_seed import log,write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,quat_matrices,make_quat


def front_depth(reg,screen,faces):
    """Rasterize the camera-facing material in local crop coordinates."""
    import sys
    from rinkspace.storage import configured_data_root
    sys.path.append(str(configured_data_root(reg.parents[4])/'runtime_tools/results3d/Lib/site-packages'))
    import moderngl
    gl=moderngl.create_standalone_context();fb=gl.simple_framebuffer((128,128),components=1,dtype='f4')
    shader=gl.program(vertex_shader='''#version 330
in vec3 pt; uniform float near_z; uniform float span; out float depth_m;
void main(){depth_m=pt.z;gl_Position=vec4(pt.xy*pt.z,(2.*(pt.z-near_z)/span-1.)*pt.z,pt.z);}''',
                      fragment_shader='''#version 330
in float depth_m; out float color; void main(){color=depth_m;}''')
    buf=gl.buffer(reserve=screen[0].nbytes);index=gl.buffer(faces.astype('i4').tobytes())
    vao=gl.vertex_array(shader,[(buf,'3f','pt')],index);fb.use();gl.enable(moderngl.DEPTH_TEST)
    depths=[]
    for frame in screen:
        shader['near_z'].value=float(frame[:,2].min()-.1);shader['span'].value=float(np.ptp(frame[:,2])+.2)
        fb.clear(depth=1.);buf.write(frame.tobytes());vao.render()
        depths.append(np.frombuffer(fb.read(components=1,dtype='f4'),np.float32).reshape(128,128))
    for obj in (vao,index,buf,shader,fb,gl):obj.release()
    return np.stack(depths)


def fit(reg,out,path,reference,events,version):
    import torch
    from torch.nn.functional import grid_sample
    from pytorch3d.transforms import axis_angle_to_matrix
    from rinkspace.viewer3d.data import ResultCatalog,CachedSequence
    def T(v):return torch.as_tensor(v,device='cuda',dtype=torch.float32)
    info,pts,shots,cam=calibration(reg);event=json.loads(events.read_text(encoding='utf8'))['opening_hand_support']
    if event['side']!='left':raise ValueError('Left-hand contact required')
    motion=ProgrammeMotion(path);packet=motion.packet;t=motion.times
    a,b=event['range'];end=event['release_end'];ix=np.flatnonzero((t>=a)&(t<=end+.22));n=len(ix)
    np.testing.assert_array_equal(pts,packet['pts'])
    ref=ProgrammeMotion(reference);base=ref(t[ix]);j=base['joints'];R=base['rotations']
    local0=quat_matrices(ref.packet['local_quaternion'][ix]);root=packet['pelvis_world_m'][ix]
    # Upper spine and chest come from the calibrated close-up; this fit owns
    # only the left arm and digits. An independently corrected stance is safe.
    native=motion(t[ix]);np.testing.assert_allclose(j[:,9],native['joints'][:,9],atol=1.e-6)
    np.testing.assert_allclose(R[:,9],native['rotations'][:,9],atol=1.e-6)
    cat=ResultCatalog(reg.parents[4],config=reference.with_suffix('')/'player/viewer3d.json')
    if cat.variants[0]['parameter_sha256']!=_sha256(reference):raise ValueError('Wrong close-up mesh')
    seq=CachedSequence.from_variant(cat,cat.variants[0]);mesh=seq.vertices[ix]
    with np.load(SMPLX_MODEL) as body:
        seg=skin_assignment(SimpleNamespace(weights=body['weights']));faces=body['f'].astype(np.int64)
        torso=np.isin(seg,[0,3,6,9,12,13,14]);torso_faces=faces[torso[faces].sum(1)>=2]
        ids=np.flatnonzero(seg==20)[::4];skin=T(body['weights'][ids])
        shaped=T(body['v_template'][ids]+np.einsum('vck,k->vc',body['shapedirs'][ids,:,:10],packet['betas']))
        posedirs=T(body['posedirs'][ids].transpose(2,0,1).reshape(486,-1))
    clock=pts[ix];shot=cam.shot_ids[ix[0]]
    with np.load(out/'subject_review'/(shot+'_limbs.npz')) as z:
        rows=np.searchsorted(z['pts'],clock);np.testing.assert_array_equal(z['pts'][rows],clock);raw=z['whole'][rows]
    det=[9]+[91+k+h for k in (5,9,17,13,1) for h in range(4)]
    obs=np.nan_to_num(raw[:,det]);weight=np.clip((obs[:,:,2]-1.5)/2.5,0,1)
    wrist=raw[:,91];good=np.isfinite(wrist).all(1)&(wrist[:,2]>1.8)
    obs[good,0,:2]=.5*(obs[good,0,:2]+wrist[good,:2]);targets=T(obs[:,:,:2]);weight=T(weight)
    scale=cam.info['metres_per_scene_unit'];centre=cam.midpoint['centre'][ix]*scale;camera=cam.midpoint['rotation'][ix]
    uv=cam.project(mesh/scale,ix);depth=np.einsum('ni,nvi->nv',camera[:,2],mesh-centre[:,None])
    # One local front-depth buffer per exposure. Torso pixels outside the
    # glove crop do not affect its fingertips, wrist or reed of the sleeve.
    crop_side=np.maximum(np.linalg.norm(obs[:,1,:2]-obs[:,-1,:2],axis=1)*3.,220).clip(220,520)
    crop=obs[:,0,:2]-crop_side[:,None]/2
    ndc=1.-2.*(uv-crop[:,None])/crop_side[:,None,None]
    screen=np.concatenate((-ndc,depth[:,:,None]),axis=2).astype('f4')
    surface=T(front_depth(reg,screen,torso_faces));visible=(surface>0).float()
    arms=[13,16,18,20,*range(25,40)];fingers=np.arange(25,40).reshape(5,3)
    levels=[[13],[16],[18],[20],fingers[:,0].tolist(),fingers[:,1].tolist(),fingers[:,2].tolist()]
    parent=packet['parents'];rest=T(packet['rest']);native_pos=T(j);native_rot=T(R);ori=T(local0)
    fade=T(ease((end+.22-t[ix])/.22));touch=T(ease((end-t[ix])/(end-b)))
    ctrl=np.arange(-5,n+7,2);bc=np.exp(-.5*((np.arange(n)[:,None]-ctrl[None,:])/1.7)**2)
    basis=T(bc/bc.sum(1,keepdims=True));latent=torch.nn.Parameter(T(np.zeros((len(ctrl),len(arms),3))))
    mapping={v:k for k,v in enumerate(arms)};opt=torch.optim.Adam([latent],lr=.025)
    K={k:T(cam.midpoint[k][ix,None]) for k in ('fx','fy','cx','cy','k1','k2','p1','p2')}
    view=T(camera);eye=T(centre);origin=T(crop);size=T(crop_side)
    def project(points):
        xyz=(view[:,None]@(points-eye[:,None])[:,:,:,None]).squeeze(-1)
        x,y=(xyz[:,:,:2]/xyz[:,:,2:]).unbind(2);rr=x*x+y*y;rad=1+rr*(K['k1']+rr*K['k2'])
        return torch.stack((K['fx']*(x*rad+2*K['p1']*x*y+K['p2']*(rr+2*x*x))+K['cx'],
                            K['fy']*(y*rad+K['p1']*(rr+2*y*y)+2*K['p2']*x*y)+K['cy']),2),xyz[:,:,2]
    def pose():
        vec=torch.einsum('nk,kbd->nbd',basis,latent)*fade[:,None,None]
        change=ori[:,arms]@axis_angle_to_matrix(vec);world={9:native_rot[:,9]};pos={9:native_pos[:,9]}
        for siblings in levels:
            for k in siblings:
                pr=parent[k];world[k]=world[pr]@change[:,mapping[k]]
                pos[k]=pos[pr]+(world[pr]@(rest[k]-rest[pr]))
        loc=ori.index_copy(1,torch.as_tensor(arms,device='cuda'),change)
        eye3=torch.eye(3,device='cuda')
        body=shaped+((loc[:,1:]-eye3).flatten(1)@posedirs).reshape(n,len(ids),3)
        rot=native_rot.index_copy(1,torch.as_tensor(arms,device='cuda'),torch.stack([world[b] for b in arms],1))
        joints=native_pos.index_copy(1,torch.as_tensor(arms,device='cuda'),torch.stack([pos[b] for b in arms],1))
        transform=torch.cat((rot,(joints-(rot@rest[:,:,None]).squeeze(-1))[:,:,:,None]),3)
        lbs=(skin@transform.flatten(2)).reshape(n,len(ids),3,4)
        vertices=(lbs[:,:,:,:3]@body[:,:,:,None]).squeeze(-1)+lbs[:,:,:,3]
        digits=joints[:,25:40].reshape(n,5,3,3)
        tips=digits[:,:,2]+.8*(digits[:,:,2]-digits[:,:,1])
        hand=torch.cat((joints[:,20:21],torch.cat((digits,tips[:,:,None]),2).flatten(1,2)),1)
        return hand,vertices,joints,change,vec
    elbow0=project(native_pos[:,18:19])[0];sampled=0
    for it in range(340):
        hand,verts,joints,change,vec=pose();image,_=project(hand);mat,z=project(verts)
        grid=2*(mat-origin[:,None])/size[:,None,None]-1
        def sample(data):return grid_sample(data[:,None],grid[:,:,None],align_corners=False)[:,0,:,0]
        w=sample(visible);surface_z=sample(surface)/w.clamp_min(.02)
        use=(w>.9).detach()*touch[:,None];gap=surface_z-z
        inside=torch.relu(.012-gap);den=use.sum().clamp_min(1)
        loss=2.6*(use*(inside/.007)**2).sum()/den
        loss+=.8*(torch.amax(use*inside,dim=1)/.009).square().mean()
        loss+=.48*(use*(torch.relu(gap-.05)/.03)**2).sum()/den
        error=image-targets
        loss+=4.3*(weight*(torch.sqrt(1+error.square().sum(2)/4.8**2)-1)).sum()/weight.sum().clamp_min(1)
        w0=torch.minimum(weight[1:],weight[:-1]);dv=error[1:]-error[:-1]
        loss+=.78*(w0*(torch.sqrt(1+dv.square().sum(2)/3.8**2)-1)).sum()/w0.sum().clamp_min(1)
        loss+=.46*((project(joints[:,18:19])[0]-elbow0)/9.).square().mean()+.55*(vec/.38).square().mean()
        loss+=.6*(torch.diff(vec,n=2,dim=0)/.048).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if it in (145,235,295):
            for g in opt.param_groups:g['lr']*=.45
        sampled=int((use>.2).sum().detach())
    if not sampled:raise ValueError('Visible glove has no torso depth evidence')
    final=pose()[3].detach().cpu().numpy();q=packet['local_quaternion'].copy()
    before=quat_matrices(q[np.ix_(ix,arms)]);alpha=fade.cpu().numpy()
    from scipy.spatial.transform import Rotation
    d=Rotation.from_matrix((before.transpose(0,1,3,2)@final).reshape(-1,3,3)).as_rotvec().reshape(n,len(arms),3)
    saved=make_quat(before@Rotation.from_rotvec((alpha[:,None,None]*d).reshape(-1,3)).as_matrix().reshape(before.shape))
    ref_q=q[np.ix_(ix,arms)];q[np.ix_(ix,arms)]=np.where((saved*ref_q).sum(2,keepdims=True)<0,-saved,saved)
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(packet,local_quaternion=q))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'native_waist_hand',path=str(dest),sha256=_sha256(dest),source=_sha256(path),torso_samples=sampled)
    return dest
