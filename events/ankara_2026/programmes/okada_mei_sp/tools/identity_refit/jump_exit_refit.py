"""Refit the free leg around the supporting leg in each original landing sequence."""
import json
import shutil
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from joint_review import SourceVideo, meta
from jump_pose_refit import READINGS
from joint_source_objective import tensor as T, qexp, matrix
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK, digest, read_json, write
from visual_body_controls import Projection, rotate, robust
from calibration.program_tracking.body_tracking.continuous_skate_mount import _swing, _unit

BASE=WORK/'four_jumps'
OUT=WORK/'flip_exit'
# The long extension after the landing is part of the exit, including after the
# preceding fit's numerical window. Times are on the original 50 Hz clock.
EXITS=[('3F',48.64,49.38,48.76,49.18),('3T',49.98,51.18,50.09,50.88),
       ('2A',78.06,79.16,78.17,78.91),('3Lz',117.64,118.98,117.77,118.66)]
IDS=[1,4,7]


def log(phase,**values):
    line=json.dumps(dict(phase=phase,**values),ensure_ascii=False)
    with (OUT/'fit.jsonl').open('a',encoding='utf8') as file:file.write(line+'\n')
    print(line,flush=True)


def fade(x):
    u=np.clip(x,0.,1.)
    return u**3*(10.+u*(-15.+6.*u))


def continuous_quats(rot):
    q=Rotation.from_matrix(rot.reshape(-1,3,3)).as_quat().reshape(*rot.shape[:-2],4)
    for k in range(1,len(q)):
        q[k]*=np.where((q[k]*q[k-1]).sum(-1)>=0,1.,-1.)[...,None]
    return q


def image_skin(source,t,body,gear):
    boxes=[];fields=[]
    for stamp,b,g in zip(t,body,gear):
        points=np.vstack([b[11:17],g.reshape(-1,2)])
        a=np.maximum([0,0],np.floor(points.min(0)-70)).astype(int)
        e=np.minimum([1920,1080],np.ceil(points.max(0)+70)).astype(int)
        im=source.read(round(stamp*12800))[a[1]:e[1],a[0]:e[0]]
        y,cr,cb=cv2.split(cv2.cvtColor(im,cv2.COLOR_RGB2YCrCb))
        skin=(cr>131)&(cb<127)&(cr.astype(float)-cb>11)&(y>40)
        distance=cv2.distanceTransform((~skin).astype('u1'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        fields.append(cv2.resize(distance,(192,192)));boxes.append(np.r_[a,e])
    return T(np.array(boxes)),T(np.array(fields))[:,None]


def ankle_seed(J,G,Rcam,b1,b2,t,on,extend,ramp):
    # Trace an outward semicircle with the original shoe pixels held on their
    # camera rays. Both ray/sphere intersections enter the continuous path search.
    ray=_unit(J[:,7]-Rcam)
    k0=Rotation.from_matrix(G[:,1].transpose(0,2,1)@G[:,4]).as_rotvec()[:,0]
    rel=t-on
    unfolding=fade((rel-.00)/.15)
    k=np.maximum(np.deg2rad(10),np.abs(k0))*(1-unfolding)+np.deg2rad(12)*unfolding
    axis=np.stack([k,k*0,k*0],1)
    rK=Rotation.from_rotvec(axis).as_matrix()
    reach=np.linalg.norm(b1+rotate_np(rK,b2),axis=-1)
    v=J[:,7]-J[:,1];h=(ray*v).sum(-1)
    d=np.linspace(-1.15,1.15,231)
    ankle=J[:,7,None]+d[None,:,None]*ray[:,None]
    lv=ankle-J[:,1,None]
    foot=((ankle-J[:,8,None])@G[:,0])
    # During the check the free foot moves from in front, around the
    # left of the skating leg, then behind. The source fixes extension timing.
    arc=fade((t-on-.035)/max(.19,(extend-on)*.66))
    angle=np.pi*(.08+.84*arc)
    radius=np.clip((np.linalg.norm((J[:,7]-J[:,8]),axis=1)+.2),.19,.62)
    expected=radius[:,None]*np.stack([np.sin(angle),np.cos(angle)],1)
    w=fade((t-on+.015)/.10)*ramp
    radial=np.linalg.norm(lv,axis=-1)
    cost=3*(radial-reach[:,None])**2+2*np.maximum(radial-(np.linalg.norm(b1)+np.linalg.norm(b2)),0)**2
    cost+=w[:,None]*(.70*(foot[:,:,0]-expected[:,None,0])**2+.32*(foot[:,:,2]-expected[:,None,1])**2)
    cost+=(1-ramp[:,None]+.014)*d[None,:]**2*5
    penalty=5*(d[:,None]-d[None,:])**2
    back=[];best=cost[0]
    for row in cost[1:]:
        v=best[:,None]+penalty;j=v.argmin(0);best=v[j,np.arange(len(d))]+row;back.append(j)
    seq=[int(best.argmin())]
    for j in reversed(back):seq.append(j[seq[-1]])
    pos=ankle[np.arange(len(t)),seq[::-1]]
    vec=(G[:,0].transpose(0,2,1)@(pos-J[:,1])[...,None])[...,0]
    hip=_swing(b1+rotate_np(rK,b2),vec)
    return hip,rK,pos,expected,w


def rotate_np(r,v):
    return (r@v[...,None])[...,0]


def fit(exit,m,z,raw,source,pr):
    name,start,end,on,extend=exit
    clock=m.pts/12800.;ids=np.flatnonzero((clock>=start)&(clock<=end));t=clock[ids]
    n=len(t);pr.camera=T(m.camera.midpoint['values'][ids]);project=lambda p:pr.proj(p/pr.ratio,slice(None))
    baseJ=z['J'][ids];baseG=z['G'][ids];Q=T(baseG[:,0])
    gear=z['gear'][ids];uv=z['uv'][ids];body=z['body'][ids]
    J=T(baseJ);old=T(baseG)
    rest=m.ref.body.J*m.ref.body.scale*pr.ratio
    b1=rest[4]-rest[1];b2=rest[7]-rest[4]
    ramp=fade(np.minimum((t-start)/.085,(end-t)/.13))
    cam=m.camera.midpoint['values'][ids,13:16]*m.camera.scale*pr.ratio
    hip0,knee0,seed,expected,arc=ankle_seed(baseJ,baseG,cam,b1,b2,t,on,extend,ramp)
    hip0=T(hip0);kinit=Rotation.from_matrix(knee0).as_rotvec()[:,0]
    initial=T(np.zeros((n,3)))
    hip=torch.nn.Parameter(initial.clone())
    flex=torch.nn.Parameter(T(kinit))
    boot=torch.nn.Parameter(initial.clone())
    left=gear[:,0];gref=old[:,7];oldrel=old[:,[0,1,4]].transpose(-1,-2)@old[:,[1,4,7]]
    material=T(np.einsum('nji,nvj->nvi',baseG[:,7],left-baseJ[:,7,None]))
    prior=T(uv[:,0]);uv_bias=prior-project(T(left)).detach()
    box,sdf=image_skin(source,t,body,uv)
    raw_k=raw[ids,13,:2]
    target=T(raw_k);conf=T(np.clip((raw[ids,13,2]-.9)/2.8,0,1))
    box_bad=(raw_k[:,0]<box[:,0].cpu().numpy())|(raw_k[:,0]>box[:,2].cpu().numpy())
    conf[box_bad]=0.
    gap_r=T(ramp); expected=T(expected);arc=T(arc);seed=T(seed)
    r0=T(b1);r1=T(b2);zero=initial[:,0]
    def mix(a,b):
        # Smooth endpoint interpolation uses the exponential patch at export;
        # inside the inspection interval its weight is exactly one.
        return a if b is None else a@matrix(qexp(b))
    v=torch.linspace(.12,.92,9,device='cuda')[None,:,None]
    def samples(a,b):return a[:,None]+v*(b-a)[:,None]
    support=torch.cat([samples(J[:,2],J[:,5]),samples(J[:,5],J[:,8])],1)
    radii=T(np.r_[np.linspace(.066,.044,9),np.array([.043,.045,.046,.044,.042,.040,.036,.032,.03])])
    rightshoe=T(gear[:,1,[0,1,3,7,8,14,22,30]])
    old_shoe_s=project(T(left)).detach()
    dt=T(m.camera.readout_times(ids))[:,None,None]*(prior[:,:,1:2]/1079.-.5)
    mask=T(ramp)[:,None,None]
    def evaluate():
        relhip=mix(hip0,hip);hg=Q@relhip
        kr=matrix(qexp(torch.stack((flex,zero,zero),1)))
        kg=hg@kr
        k=J[:,1]+rotate(hg,r0);a=k+rotate(kg,r1)
        bg=gref@matrix(qexp(boot))
        loc=torch.stack([relhip,kr,kg.transpose(-1,-2)@bg],1)
        xyz=a[:,None]+rotate(bg[:,None],material)
        d=project(xyz)-old_shoe_s
        px=prior+d+dt*torch.gradient(d,spacing=(.02,),dim=0)[0]
        return k,a,bg,loc,xyz,px
    opt=torch.optim.Adam([hip,flex,boot],lr=.024)
    active=T(fade((t-on+.005)/.09)*fade((end-t)/.15))
    knee_target=T(np.interp(t-on,[-2,-.08,0,.08,.16,3],[17,18,31,27,12,10]))*np.pi/180
    confidence=active*gap_r
    for it in range(550):
        k,a,bg,loc,xyz,px=evaluate()
        pole=rotate(Q.transpose(-1,-2),k-J[:,1])
        delta=rotate(Q.transpose(-1,-2),a-J[:,8])
        line=torch.cat((samples(J[:,1],k),samples(k,a)),1)
        cloud=project(line)
        grid=2*(cloud-box[:,None,:2])/(box[:,None,2:]-box[:,None,:2])-1
        skin=torch.nn.functional.grid_sample(sdf,grid[:,:,None],align_corners=False,padding_mode='border')[:,0,:,0]
        sep=torch.cdist(line,support)
        collision=torch.relu(radii[None,:,None]+radii[None,None,:]+.010-sep).amax((1,2))
        bootgap=torch.relu(.073-torch.cdist(line,rightshoe)).amax((1,2))
        leftboot=torch.relu(.078-torch.cdist(xyz[:,[0,1,3,7,8,14,22,30]],support)).amax((1,2))
        err=px-prior
        # Source-registered rigid shoe pixels and visible shin/thigh material
        # enter the same fit as sided clearance and the positive hinge.
        pixloss=robust(err,8).mean()
        L=1.6*pixloss+1.6*robust(torch.relu(skin-2),9).mean()
        L+=.26*(conf*robust(project(k[:,None])[:,0]-target,9).mean(1)).mean()
        L+=210000*(collision.square()+bootgap.square()+leftboot.square()).mean()
        L+=4000*(arc*torch.relu(.045-delta[:,0]).square()).mean()
        L+=410*(arc[:,None]*(delta[:,[0,2]]-expected).square()).mean()
        L+=220*(active*(flex-knee_target).square()).mean()+23000*torch.relu(.035-flex).square().mean()
        L+=500*(active*torch.relu(flex-.57).square()).mean()
        L+=65*hip.square().mean()+50*boot.square().mean()
        L+=550*torch.relu(.65-loc[:,2].diagonal(dim1=-2,dim2=-1).sum(-1)).square().mean()
        L+=260*(torch.relu(-.02-pole[:,0]).square()*active).mean()
        L+=350*((1-gap_r)[:,None,None,None]*(loc-oldrel).square()).mean()
        L+=60*((a-seed)**2).mean()
        step=loc[:-1].transpose(-1,-2)@loc[1:]
        L+=2600*(step[1:]-step[:-1]).square().mean()+175*(loc[1:]-loc[:-1]).square().mean()
        L+=18000*(a[2:]-2*a[1:-1]+a[:-2]).square().mean()
        if it%100==0 or it==549:
            log('fit',jump=name,iteration=it,loss=float(L.detach()),shoe_fit_px=float(err.detach().norm(dim=-1).median()),
                max_envelope_overlap_m=float(collision.detach().max()),min_left_cm=float(delta.detach()[active>.9,0].min()*100))
        opt.zero_grad();L.backward();opt.step()
        if it in (270,400,490):
            for group in opt.param_groups:group['lr']*=.43
    rot=evaluate()[3].detach().cpu().numpy()
    oldloc=oldrel.detach().cpu().numpy()
    change=Rotation.from_matrix((oldloc.transpose(0,1,3,2)@rot).reshape(-1,3,3)).as_rotvec().reshape(n,3,3)
    rot=oldloc@Rotation.from_rotvec((ramp[:,None,None]*change).reshape(-1,3)).as_matrix().reshape(n,3,3,3)
    q=continuous_quats(rot);dq=[]
    for stamp,anchor in [(start,q[0]),(end,q[-1])]:
        h=.00002
        near=m(np.array([stamp-h,stamp+h]),surface=False)['body_local_rotation'][:,np.array(IDS)-1]
        vq=continuous_quats(near);vq*=np.where((vq*anchor).sum(-1)>=0,1.,-1.)[...,None]
        dq.append((vq[1]-vq[0])/(2*h))
    return t-clock[0],q,dq


def run():
    OUT.mkdir(exist_ok=True)
    log('start',parent=digest(BASE/'candidate.npz'),device=torch.cuda.get_device_name(),source_windows=EXITS)
    m=ProgrammeMotion(BASE);pr=Projection(m)
    with np.load(BASE/'result.npz') as z:
        data={k:z[v] for k,v in dict(J='native22_world_mid',G='native_body_FK_world_R_mid',gear='gear_world_mid',uv='equipment_uv',body='COCO_uv').items()}
    raw=np.load(WORK/'visible_programme/wholebody133.npz')['raw']
    source=SourceVideo(meta['source']['path'],(1,12800))
    times=[];quats=[];slopes=[];off=[0]
    for exit in EXITS:
        t,q,dq=fit(exit,m,data,raw,source,pr)
        times.extend(t);quats.extend(q);slopes.append(dq);off.append(len(times))
    note=read_json(BASE/'fit_summary.json')
    note['jump_exit_refit']=dict(parent=digest(BASE/'candidate.npz'),method=digest(Path(__file__)),
        source_windows=EXITS,physical_joints=IDS,material='Source skin and source-registered full skate samples',
        depth='Free leg arcs from the crossed position around the left side and trails the right landing leg.')
    data=read_json(BASE/'source.json');data['single_programme_joint_trajectory']=note
    write(OUT/'fit_summary.json',note);write(OUT/'source.json',data)
    for name in ['candidate','trajectory']:
        with np.load(BASE/(name+'.npz')) as z:p=dict(z)
        p.update(csk_exit_seconds=times,csk_exit_offsets=off,csk_exit_quat=quats,csk_exit_quat_d1=slopes)
        if name=='candidate':p['source_evidence_sha256']=digest(OUT/'source.json')
        else:p['candidate_sha256']=digest(OUT/'candidate.npz')
        tmp=OUT/(name+'.pending.npz');np.savez_compressed(tmp,**p);tmp.replace(OUT/(name+'.npz'))
    for name in ['modes.npz','visible_observations.npz','QUERY_POSE.cmd']:shutil.copyfile(BASE/name,OUT/name)
    log('saved',candidate=digest(OUT/'candidate.npz'))


if __name__=='__main__':
    run()
