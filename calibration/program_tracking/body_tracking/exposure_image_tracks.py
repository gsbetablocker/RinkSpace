"""Image-only articulated tracks. One record per real camera exposure, including cut overlaps.

Do not use a fitted 3D pose as a cue for detection, association or review.
"""
import argparse
from pathlib import Path
import hashlib
import json
import time

import cv2
import numpy as np

from rinkspace.storage import AssetStore
from .exposure_body_fit import frozen_camera
from .exposure_body_review import source_sequence


def digest(path):
    with open(path, 'rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def norm(x):
    return np.linalg.norm(x, axis=-1)


class Source:
    def __init__(self, camera, poses, out):
        self.data = AssetStore(Path.cwd()).data
        self.rec, self.t = frozen_camera(camera)
        t = self.t
        self.video = self.data / self.rec['source']
        self.obs, self.out = Path(poses), Path(out)
        self.out.mkdir(exist_ok=True, parents=True)
        a = t.motion_axis()
        s = np.sort(a.sample_rows)
        self.s = s
        self.frame, self.pts, self.shot = t.frame[s], t.pts[s], t.shot[s]
        self.n = len(s)
        self.stamps = dict(rows=s, frame=self.frame, pts=self.pts, shot=self.shot,
                           motion_index=a.row_to_state[s], motion_ns=a.time_ns[a.row_to_state[s]],
                           time_base=t.time_base, source_sha256=self.rec['source_sha256'],
                           camera_sha256=self.rec['sha256'])
        step = 1e9 * t.motion_rate[1] / t.motion_rate[0]
        self.cut = np.r_[True, (self.shot[1:] != self.shot[:-1]) |
                        (np.abs(np.diff(self.stamps['motion_ns'])-step)>1)]
        self.primary = load(self.obs/'pose_v1.npz')
        flip = load(self.obs/'flip.npz')
        for data in (self.primary, flip):
            for key in ('frame','pts','source_sha256','camera_sha256'):
                np.testing.assert_array_equal(data[key], getattr(t,key) if key in ('frame','pts')
                                              else self.stamps[key])
        self.flip = flip['whole'][s][:,flip['permutation23']]
        self.forward = self.primary['whole'][s,:23]
        self.box = self.primary['boxes'][s].astype(float)
        self.height = np.maximum(self.box[:,3]-self.box[:,1], self.box[:,2]-self.box[:,0])
        cv2.setNumThreads(2)

    def images(self, indices=None):
        if indices is None:
            indices = np.arange(self.n)
        return source_sequence(self.video, self.pts[indices], self.t.time_base)

    def saved(self, name):
        obj = load(self.out/(name+'.npz'))
        for k,v in self.stamps.items():
            np.testing.assert_array_equal(obj[k],v)
        return obj

    def save(self, name, **kwargs):
        p = self.out/(name+'.npz')
        tmp = p.with_suffix('.part.npz')
        np.savez_compressed(tmp, **self.stamps, **kwargs)
        tmp.replace(p)


def detect(src, model):
    """Fresh whole, mirror and enlarged pelvis-to-boot RTMW passes, in native pixels."""
    from .programme_seed import _open_rtmw_session, _RTMW_MEAN, _RTMW_STD, _rtmw_top_down_crop
    from .exposure_ptz_pipeline import _decode_rtmw_simcc, FLIP_PERMUTATION23
    from .programme_pose_evidence import source_peak_confidence
    sess = _open_rtmw_session(model)
    print(sess.get_providers(), flush=True)
    start = time.time()
    result = []
    batch = []
    for i, im in enumerate(src.images()):
        b = src.box[i]
        xy = src.forward[i,11:23,:2]
        ht = src.height[i]
        box = np.r_[np.nanmin(xy,axis=0)-[.10*ht,.14*ht], np.nanmax(xy,axis=0)+[.10*ht,.11*ht]]
        if not np.isfinite(box).all() or np.min(box[2:]-box[:2])<32:
            box = b
        for region,pad in ((b,1.15),(box,1.04)):
            crop,cen,size = _rtmw_top_down_crop(im,region,padding=pad)
            inp = ((crop.astype(np.float32)-_RTMW_MEAN)/_RTMW_STD).transpose(2,0,1)
            batch.extend([(inp,cen,size),(inp[:,:,::-1],cen,size)])
        if len(batch)<32 and i+1 < src.n:
            continue
        inp,cen,size = map(np.stack,zip(*batch))
        x,y = sess.run(None, {sess.get_inputs()[0].name:inp})
        pts,conf = _decode_rtmw_simcc(x[:,:23],y[:,:23],cen,size)
        pts[1::2,:,0] = 2*cen[1::2,None,0]-pts[1::2,:,0]-.5*size[1::2,None,0]/288.
        out = np.concatenate([pts,conf[...,None]],axis=-1)
        out[1::2]=out[1::2,FLIP_PERMUTATION23]
        result.append(out.reshape(-1,4,23,3))
        batch.clear()
        if (i+1)%400==0 or i==7:
            print(i+1,round(time.time()-start,1),np.percentile(conf,[5,50,95]),flush=True)
    raw=np.concatenate(result)
    q=raw.copy()
    q[...,2]=source_peak_confidence(raw[...,2])
    src.save('detector', peaks=raw[...,2], landmarks=q, model=digest(model),
             passes=['whole','mirror','legs','legs_mirror'])
    print('detector',src.n,'time',round(time.time()-start,1),flush=True)

def boot_chips(src):
    """Build bounded native patches. SAM cutouts are weak masks, not foot identities."""
    folder=src.out/'chips'
    folder.mkdir(exist_ok=True)
    masks=sorted((src.obs/'boot'/'masks').glob('?????_?????.npz'))
    count=0
    stream=iter(src.images())
    info=[]
    for path in masks:
        m=load(path)
        r0=int(path.stem[:5])
        ix=np.flatnonzero((src.s>=r0)&(src.s<r0+len(m['pts'])))
        chips=[]
        for i in ix:
            assert i==count
            im=next(stream)
            r=src.s[i]-r0
            assert src.pts[i]==m['pts'][r] and src.frame[i]==m['frame'][r]
            for side in range(2):
                x,y,x2,y2=m['crop_boxes'][r,side]
                mask=np.unpackbits(m['masks'][r,side],axis=-1)
                crop=im[y:y2,x:x2]
                mm=cv2.moments(mask)
                mid=np.array([mm['m10'],mm['m01']])/max(1,mm['m00'])
                k=src.forward[i,15+side,:2]-[x,y]
                if mm['m00']<100 or norm(mid-k)>100:
                    mid=np.array([128,128])
                offset=np.clip(np.rint(mid)-96,0,64).astype(int)
                a,b=offset
                chip=crop[b:b+192,a:a+192]
                mk=mask[b:b+192,a:a+192]
                assert chip.shape==(192,192,3)
                chips.append(np.dstack([chip,mk*255]))
                info.append([i,side,x+a,y+b,m['iou'][r,side],mk.sum()])
            count+=1
        if chips:
            np.savez_compressed(folder/path.name,rgba=np.stack(chips))
        if count%500<140:
            print('patches',count,flush=True)
    assert count == src.n
    src.save('patches', meta=np.asarray(info))


def read_labels(src):
    import csv
    idx={f:i for i,f in enumerate(src.frame)}
    with (src.out/'reads.csv').open(encoding='utf-8-sig') as fp:
        for row in csv.DictReader(fp):
            i=idx[int(row['frame'])]
            if src.pts[i]!=int(row['pts']):
                raise ValueError('incorrect evidence time')
            uv=np.array([[float(row[f'{key}_x']),float(row[f'{key}_y'])]
                         for key in ('tail','front')])
            yield i,row,uv


def appearance_net():
    """Scale-augmented. All heads operate without an ankle or 3D input."""
    import torch
    import torch.nn as nn
    def block(a,b,stride=1):
        return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.SiLU(),
                             nn.Conv2d(b,b,3,1,1,bias=False),nn.BatchNorm2d(b),nn.SiLU())
    def up(x):
        return torch.nn.functional.interpolate(x,scale_factor=2,mode='nearest')
    class Detector(nn.Module):
        def __init__(self):
            super().__init__()
            self.a=block(4,24,2)
            self.b=block(24,48,2)
            self.c=block(48,96,2)
            self.d=block(96,128,2)
            self.e=block(128+96,80)
            self.f=block(80+48,48)
            self.g=block(48+24,32)
            self.out=nn.Conv2d(32,6,1)
        def forward(self,x):
            y=x.mean(1,keepdim=True)
            z=(y-torch.nn.functional.avg_pool2d(y,11,1,5,count_include_pad=False)).clamp(-1.5,1.5)
            a=self.a(torch.cat([x,z*2],1))
            b=self.b(a)
            c=self.c(b)
            d=self.d(c)
            c=self.e(torch.cat([c,up(d)],1))
            b=self.f(torch.cat([b,up(c)],1))
            return self.out(self.g(torch.cat([a,up(b)],1)))
    return Detector()


def train(src, steps=4300):
    """Weak supervision from confident SAM masks, point estimates from native video.
    Ignore a neighbouring boot outside the local disk, censored labels and unlabeled heads.
    """
    import torch
    import torch.nn.functional as F
    torch.manual_seed(2026)
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32=True
    A=src.saved('patches')['meta']
    boxes=np.concatenate([load(p)['rgba'] for p in sorted((src.out/'chips').glob('?????_?????.npz'))])
    n=len(boxes)
    assert n==len(A)==2*src.n
    xy=np.arange(192)
    mask=boxes[:,:,:,3]>0
    center=np.stack([mask.sum(1)@xy,mask.sum(2)@xy],axis=1)/np.maximum(1,A[:,5,None])
    origin=A[:,2:4]
    cent=center+origin
    q=np.arange(n)
    ref=src.forward[q//2,15+q%2]
    targets=np.zeros((n,4,2),np.float32)
    targets[:,0]=center
    targets[:,1]=ref[:,:2]-origin
    supervised=np.zeros(n,bool)
    for i,row,uv in read_labels(src):
        pair=np.array([i*2,i*2+1])
        j=pair[np.argmin(norm(cent[pair]-uv.mean(0)))]
        if norm(cent[j]-uv.mean(0))>89 or np.max(abs(uv-origin[j]-96))>95:
            continue
        if float(row['sigma'])<=9.0:
            targets[j,2:]=uv-origin[j]
            supervised[j]=True
    valid=((A[:,4]>.60)&(A[:,5]>900)&(A[:,5]<14200)&(norm(cent-ref[:,:2])<72)
           &(norm(cent-cent[q^1])>70)&(norm(center-96)<35)&(ref[:,2]>.48))
    supervised &= (norm(center-96)<40)&(A[:,5]>460)
    if supervised.sum()<10:
        raise ValueError('Too few annotated blades')
    print('examples',int(valid.sum()),int(supervised.sum()),flush=True)
    T=lambda x:torch.as_tensor(x,device='cuda')
    negative=src.saved('background')['chips'] if (src.out/'background.npz').exists() else None
    if negative is not None:
        neg=len(negative)
        boxes=np.concatenate((boxes,np.pad(negative,((0,0),(0,0),(0,0),(0,1)))))
        targets=np.concatenate([targets,np.full((neg,4,2),96,np.float32)])
    im=T(boxes).permute(0,3,1,2)
    target=T(np.nan_to_num(targets))
    tag=T(np.pad(supervised,(0,len(boxes)-n),constant_values=True))
    ok=T(np.pad(valid,(0,len(boxes)-n),constant_values=True))
    groups=list(map(lambda k:T(np.flatnonzero(k)),(valid,supervised)))
    sizes=[24,16]
    if negative is not None:
        sizes=[19,15,6]
        groups.append(T(np.arange(n,len(boxes))))
    torch.set_float32_matmul_precision('high')
    model=appearance_net().cuda().to(memory_format=torch.channels_last).train()
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,fused=True)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,.002,steps,pct_start=.09)
    b=40
    grid=T(np.stack(np.mgrid[:144,:144][::-1],-1).copy().astype('f'))
    small=grid[::2,::2]
    start=time.time()
    rand=lambda *dims:torch.rand(*dims,device='cuda')
    bandwidth=T(np.array([185,132,68,68],np.float32))[None,:,None,None]
    gains=T(np.array([1.,1.3,1.,3.,3.,2.2],np.float32))[None,:,None,None]
    for step in range(steps):
        ids=torch.cat([g[torch.randint(len(g),(nn,),device='cuda')] for g,nn in zip(groups,sizes)])
        a=(rand(b)-.5)*6.283
        a=torch.where(rand(b)>.62,a*.195,a)
        co,si=torch.cos(a),torch.sin(a)
        factor=.75+rand(b)*.75
        rot=torch.stack([co,-si,si,co],1).reshape(b,2,2)
        rot[:,:,0]*=torch.where(rand(b,1)<.5,-1.,1.)
        offset=96+37*(rand(b,2)-.5)
        u=(grid-72).reshape(1,-1,2)@rot
        uv=u*factor[:,None,None]+offset[:,None,:]
        source=F.grid_sample(im[ids].float(),(uv.reshape(b,144,144,2)-95.5)/95.5,
                             padding_mode='border',align_corners=True)
        t0=source[:,3:4,::2,::2]/255
        bins=(target[ids]-offset[:,None])@rot.transpose(1,2)/factor[:,None,None]+72
        d2=((small[None,None]-bins[:,:,None,None])**2).sum(4)
        maps=torch.exp(-d2/bandwidth)
        # A finite segment is the blade-axis target. Endpoints carry independent uncertainty.
        vec=bins[:,3]-bins[:,2]
        qv=small[None]-bins[:,2,None,None]
        t=((qv*vec[:,None,None]).sum(3)/vec.square().sum(1).clamp(min=1)[:,None,None]).clamp(0,1)
        axis=(qv-vec[:,None,None]*t[...,None]).square().sum(3)
        truth=torch.cat([t0,maps,torch.exp(-axis[:,None]/19.)],1)
        truth*=(ids<n)[:,None,None,None]
        trust=torch.stack([ok[ids],ok[ids],ok[ids],tag[ids],tag[ids],tag[ids]],1)
        weights=trust.float()[:,:,None,None]*(.08+1.75*truth)
        weights*=gains
        weights*=torch.where(ids[:,None,None,None]>=n,2.2,1.)
        weights*=torch.where(d2[:,0:1]<4900,1.,.23)
        im0=(source[:,:3]-173.)/65.
        noisy=(im0*(.74+.52*rand(b,1,1,1))+.5*(rand(b,1,1,1)-.5)
               +.20*(rand(b,3,1,1)-.5)+.034*torch.randn_like(im0))
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            pred=model(noisy.contiguous(memory_format=torch.channels_last))
        loss=((pred.float().sigmoid()-truth).square()*weights).mean()*100
        loss.backward()
        opt.step()
        scheduler.step()
        if step%400==0 or step==steps-1:
            print('heatmaps',step,round(float(loss.detach()),4),round(time.time()-start,1),flush=True)
            torch.save(dict(params=model.state_dict(),steps=step+1,reads=digest(src.out/'reads.csv'),
                            camera=src.stamps['camera_sha256'],source=src.stamps['source_sha256']),
                       src.out/'appearance.tmp')
            (src.out/'appearance.tmp').replace(src.out/'appearance.pt')


def restore(src):
    import torch
    torch.set_num_threads(3)
    model=appearance_net()
    packet=torch.load(src.out/'appearance.pt',map_location='cpu',weights_only=True)
    if (packet['reads']!=digest(src.out/'reads.csv') or packet['source']!=src.stamps['source_sha256']
            or packet['camera']!=src.stamps['camera_sha256']):
        raise ValueError('Incompatible chip model')
    model.load_state_dict(packet['params'])
    return model.eval().to(device='cuda',memory_format=torch.channels_last)


def infer(model, images, flip=True):
    import torch
    t=torch.as_tensor(np.stack(images),device='cuda').permute(0,3,1,2)
    t=(t.float()-173.)/65.
    if flip:
        t=torch.cat([t,t.flip(3)])
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        r=model(t).float().sigmoid()
        if flip:
            r1,r2=r.chunk(2,0)
            r=.5*(r1+r2.flip(3))
    return r


def locations(pred,count=10):
    import torch
    import torch.nn.functional as F
    h,w=pred.shape[-2:]
    p=pred[:,1:5]
    mx=F.max_pool2d(p,15,1,7)
    values,ind=(p*(p==mx)).flatten(-2).topk(count)
    loc=torch.stack([(ind%w)*2+.5,(ind//w)*2+.5,values],-1)
    return loc.cpu().numpy()


def scan(src):
    """Proposal generator on the complete athlete box, independent of detected joints."""
    model=restore(src)
    w,h=672,736
    boxes=src.box
    center=.5*(boxes[:,2:]+boxes[:,:2])
    scale=np.maximum((boxes[:,2]-boxes[:,0])/w,(boxes[:,3]-boxes[:,1])/h)*1.32
    scale=np.clip(scale,.64,2.4)
    origin=center-scale[:,None]*[w/2,h/2]
    tr=np.zeros((src.n,2,3),np.float32)
    tr[:,:,:2]=np.eye(2)*scale[:,None,None]
    tr[:,:,2]=origin
    start=time.time()
    batch=[]
    peaks=[]
    for i,im in enumerate(src.images()):
        batch.append(cv2.warpAffine(im,tr[i],(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE))
        if len(batch)>=8 or i==src.n-1:
            peaks.append(locations(infer(model,batch),12))
            batch.clear()
            if (i+1)%800==0:
                print(i+1,time.time()-start,flush=True)
    pk=np.concatenate(peaks)
    pk[...,:2]=pk[...,:2]*scale[:,None,None,None]+origin[:,None,None]
    src.save('scan',proposals=pk,scale=scale,origin=origin,weights=digest(src.out/'appearance.pt'))
    print('full scan',src.n,time.time()-start,flush=True)


def negatives(src):
    """Mine confusing background/wrist patches far from every detector's foot proposals."""
    pk=src.saved('scan')['proposals']
    d=src.saved('detector')['landmarks']
    take=np.arange(0,src.n,2)
    res=[]
    where=[]
    for i,im in zip(take,src.images(take)):
        allpts=np.vstack([d[i,:,15:].reshape(-1,3),src.forward[i,15:],src.flip[i,15:]])
        allpts=allpts[(allpts[:,2]>.20)&np.isfinite(allpts).all(1),:2]
        if not len(allpts):
            continue
        avoid=max(132,.205*src.height[i])
        opts=pk[i,0]
        safe=(norm(opts[:,:2,None].transpose(0,2,1)-allpts).min(1)>avoid)
        if not np.any(safe):
            continue
        c=np.flatnonzero(safe)[0]
        x,y=np.clip(np.rint(opts[c,:2]-96),[0,0],[1728,888]).astype(int)
        res.append(im[y:y+192,x:x+192].copy())
        where.append([i,x,y])
    src.save('background',chips=np.stack(res),where=np.array(where))
    print('distractors',len(res))


def hints(src, events):
    """Only source-reviewed action intervals. All coordinates are from image measurements."""
    mask=np.zeros((src.n,2),bool)
    spin=mask.copy()
    grip=mask.copy()
    front=np.full(src.n,-1,np.int8)
    flight=np.zeros(src.n,bool)
    if events:
        e=json.loads(events.read_text('utf-8-sig'))
        if e['source_sha256']!=src.rec['source_sha256']:
            raise ValueError('source mismatch')
        for key,field in (('spin_holds',spin),('spin_stance',spin),('grips',grip),('stance_review',mask),
                          ('reviewed_glides',mask),('ice_contacts',mask),('occlusions',None)):
            for row in e.get(key,[]):
                # A knee, palm or forearm can carry load without its skate
                # touching the ice. Only explicit blade contacts vote here.
                if key=='ice_contacts' and row.get('part')!='blade':
                    continue
                a,b=row['frame_range']
                inside=(src.frame>=a)&(src.frame<=b)
                if field is None:
                    if row['front_joint'] in (7,8):
                        front[inside]=row['front_joint']-7
                    continue
                foot=row.get('support',row.get('side'))
                if foot in ('L','R'):
                    field[inside,int(foot=='R')]=True
        for row in e.get('flights',[]):
            flight|=(src.pts>max(row['takeoff_pts']))&(src.pts<min(row['landing_pts']))
    mask[spin.any(1)]=spin[spin.any(1)]
    mask[flight]=False
    return dict(stance_hint=mask,spin=spin,grip=grip,front=front,flight=flight)


def viterbi(cost,transition,cut):
    """Frame-local alternatives. Never propagate an identity across different views."""
    n,m=cost.shape
    trace=np.zeros((n,m),np.int32)
    order=np.zeros(n,np.int32)
    for i in range(n):
        if cut[i]:
            v=cost[i]
        else:
            prev=v[:,None]+transition[i-1]
            trace[i]=np.argmin(prev,axis=0)
            v=cost[i]+prev.min(axis=0)
        order[i]=v.argmin()
    for i in range(n-1,0,-1):
        if not cut[i]:
            order[i-1]=trace[i,order[i]]
    return order


def fuse(src):
    from scipy.special import expit
    data=src.saved('detector')
    new=data['landmarks']
    new[...,2]=expit((data['peaks']-5.1)/.75)
    candidates=np.concatenate((new,src.forward[:,None],src.flip[:,None]),axis=1).astype('f')
    candidates=np.nan_to_num(candidates)
    w=candidates[...,2]*np.array([1.35,1.25,.82,.78,.86,.81])[None,:,None]
    w[:,2:4,:11]=0
    xy=candidates[...,:2]
    delta=norm(xy[:,:,None]-xy[:,None,:])/(src.height[:,None,None,None]*.032+1.7)
    kernels=np.exp(-.5*delta**2)
    density=(kernels*w[:,None]).sum(2)*np.minimum(w*3,1)
    ii,jj=np.indices((src.n,23))
    best=np.argmax(density,1)
    support=w*kernels[ii,best,:,jj].transpose(0,2,1)**1.6
    mass=support.sum(1)
    centers=(support[...,None]*xy).sum(1)/np.maximum(mass[...,None],1e-8)
    q=np.minimum(mass/np.where(np.arange(23)<11,3.5,4.6),1)
    return np.concatenate([centers,q[...,None]],-1),candidates


def leg_centers(legs):
    return legs[...,1,:2]*.38+legs[...,2,:2]*.25+legs[...,3,:2]*.09+legs[...,4,:2]*.28


def legs_from(x):
    return x[...,[[13,15,17,18,19],[14,16,20,21,22]],:]


def transition_for(points,h,scale,cap):
    # Camera translation cancels in a relative vector. Saturate cost at fast spin rates.
    d=norm(points[1:,None]-points[:-1,:,None])/(h[1:,None,None]*scale+2.)
    return np.minimum(d*d,cap)


def associate(src,events):
    prior=hints(src,events)
    checked,visibility=center_reads(src)
    fused,cand=fuse(src)
    pk=src.saved('scan')['proposals'][:,0]
    h=src.height
    legs=legs_from(np.concatenate([fused[:,None],cand],1))
    legs=np.concatenate([legs,legs[:,:,::-1]],1)
    sign=(np.arange(legs.shape[1])>=7)
    centers=leg_centers(legs)
    ank=legs[:,:,:,1,:2]
    knees=legs[:,:,:,0,:2]
    score=legs[:,:,:,:2,2].mean((2,3))
    distance=norm(centers[:,:,:,None]-pk[:,None,None,:,:2])
    votes=np.exp(-.5*(distance/(h[:,None,None,None]*.042+3))**2)*pk[:,None,None,:,2]**2
    support=votes.max(3)
    shared=(votes.argmax(3)[:,:,0]==votes.argmax(3)[:,:,1])
    scale=h[:,None]
    unary=(1.-score)*1.6-1.7*support.sum(2)+.72*sign+np.tile([-.43,0,.06,.18,.21,.12,.16],2)
    unary+=.74*shared*support.min(2)
    shin=norm(ank-knees)/scale[...,None]
    unary+=np.maximum(0,shin-.395).sum(-1)*10
    dy=(centers[:,:,0,1]-centers[:,:,1,1])/scale
    direction=prior['spin'].astype(float)+prior['grip'][:,::-1]
    unary+=np.clip(.2-(direction[:,0]-direction[:,1])[:,None]*dy*11,0,5)
    unary+=np.clip(.1-(prior['stance_hint'][:,0].astype(float)-
                       prior['stance_hint'][:,1])[:,None]*dy*6,0,1.8)
    unary+=np.nan_to_num(np.minimum(9,norm(centers-checked[:,None])/scale[:,:,None]*13)).sum(2)
    evidence=np.full((src.n,2,2,2),np.nan)
    err=np.full((src.n,2),np.inf)
    types=np.full((src.n,2),'',dtype='<U32')
    pending=[]
    for i,row,uv in read_labels(src):
        g='LR'.find(row['foot'])
        if g<0:
            pending.append((i,uv,row))
            continue
        sigma=float(row['sigma'])
        if sigma<err[i,g] or row['source']=='source_recheck':
            evidence[i,g],err[i,g],types[i,g]=uv,sigma,row['source']
        d=norm(centers[i,:,g]-uv.mean(0))/h[i]
        unary[i]+=np.minimum(np.maximum(d-.067,0)*20,4.5)
    diff=centers[:,:,0]-centers[:,:,1]
    kneev=knees[:,:,0]-knees[:,:,1]
    trans=transition_for(diff,h,.113,5.3)+transition_for(kneev,h,.107,2.5)
    trans+=.32*(sign[:,None]!=sign[None])
    choice=viterbi(unary,trans,src.cut)
    idx=np.arange(src.n)
    selected=legs[idx,choice].copy()
    for side,ids in enumerate(([13,15,17,18,19],[14,16,20,21,22])):
        fused[:,ids]=selected[:,side]
    main=centers[idx,choice]
    for i,uv,row in pending:
        d=norm(main[i]-uv.mean(0))
        g=int(d.argmin())
        if d[g]<.17*h[i] and abs(d[0]-d[1])>.04*h[i] and err[i,g]>float(row['sigma']):
            evidence[i,g],err[i,g],types[i,g]=uv,float(row['sigma']),row['source']
    return dict(person=fused,order=choice,initial=main,reads=evidence,sigma=err,
                labels=types,checked=checked,visibility=visibility,**prior)


def locate(src,state):
    # A finite null candidate prevents one foreground shoe from being used twice.
    p=src.saved('scan')['proposals'][:,0]
    x=state['initial']
    h=src.height
    i=np.arange(src.n)
    d=norm(p[:,None,:,:2]-x[:,:,None])
    sig=h[:,None,None]*np.where(state['grip'][:,:,None],.148,.072)+3
    score=np.minimum(8,(d/sig)**2)-6*np.maximum(0,p[:,None,:,2]-.43)
    ref=state['reads'].mean(2)
    score+=np.nan_to_num(np.minimum(6,(norm(p[:,None,:,:2]-ref[:,:,None])/(.092*h[:,None,None]))**2))
    score=np.concatenate([score,np.full((src.n,2,1),-.08)],2)
    score2=score[:,0,:,None]+score[:,1,None,:]
    same=norm(p[:,:,None,:2]-p[:,None,:,:2])<.043*h[:,None,None]
    score2[:,:-1,:-1]+=same*12
    ids=np.stack(np.unravel_index(score2.reshape(src.n,-1).argmin(1),score2.shape[1:]),axis=1)
    match=p[i[:,None],np.minimum(p.shape[1]-1,ids)]
    match[ids==p.shape[1],2]=0
    target=np.where((match[...,2]>.45)[...,None],match[...,:2],x)
    delta=np.nan_to_num(ref-target)
    target+=np.where(norm(delta)[:,:,None]>.095*h[:,None,None],delta*.93,delta*.25)
    # In a spin two ankle responses often merge onto the supporting foot.
    # Reopen the entire body region. A distant peak must agree with the grip
    # or with the spatial envelope of the surrounding free leg.
    for k in np.flatnonzero(state['spin'].any(1)):
        g=int(state['spin'][k,0])
        base=target[k,1-g]
        if norm(target[k,g]-base)>.16*h[k] and match[k,g,2]>.51:
            continue
        pts=p[k,:,:2]
        wrists=state['person'][k,[9,10],:2]
        d=norm(pts[:,None]-wrists).min(1)/h[k]
        valid=(pts[:,1]<base[1]-.145*h[k])&(norm(pts-base)>.18*h[k])
        if state['grip'][k,g]:
            rank=p[k,:,2]-.36*np.minimum(d,.7)
            valid&=(d<.34)|(p[k,:,2]>.73)
        else:
            valid&=(p[k,:,2]>.71)&(norm(pts-x[k,g])<.49*h[k])
            rank=p[k,:,2]-.08*np.minimum(norm(pts-x[k,g])/h[k],1)
        choose=np.argmax(np.where(valid,rank,-5))
        if valid[choose] and rank[choose]>.43:
            target[k,g]=pts[choose]
            match[k,g]=p[k,choose]
        elif state['grip'][k,g] and norm(target[k,g]-base)<.13*h[k]:
            target[k,g]=wrists.mean(0)
            match[k,g,2]=0
    for k,g in zip(*np.where(np.isfinite(state['checked'][...,0]))):
        hint=state['checked'][k,g]
        j=norm(p[k,:,:2]-hint).argmin()
        match[k,g]=p[k,j]
        if norm(p[k,j,:2]-hint)>.08*h[k]:
            match[k,g,2]=0
        target[k,g]=hint
    return target,match


def detail(src,events):
    """Two magnifications of native data. Keep the local texture for forward/backward flow."""
    import torch
    state=associate(src,events)
    target,match=locate(src,state)
    origin=np.rint(target-96).astype(np.int32)
    origin=np.clip(origin,[0,0],[1728,888])
    src.save('layout',**state,target=target,match=match,origin=origin,
             events=digest(events) if events else '',reads_sha=digest(src.out/'reads.csv'))
    model=restore(src)
    folder=src.out/'detail'
    folder.mkdir(exist_ok=True)
    block=[]
    start=time.time()
    for i,im in enumerate(src.images()):
        for x,y in origin[i]:
            block.append(im[y:y+192,x:x+192].copy())
        if len(block)<192 and i<src.n-1:
            continue
        grey=np.stack([cv2.cvtColor(p,cv2.COLOR_BGR2GRAY) for p in block])
        heat=[]
        for a in range(0,len(block),32):
            batch=block[a:a+32]
            big=[cv2.resize(im,(256,256)) for im in batch]
            small=infer(model,batch)
            wide=torch.nn.functional.interpolate(infer(model,big),size=(96,96),
                                                 mode='bilinear',align_corners=False)
            heat.append(((small*.65+wide*.35)*255).round().byte().cpu().numpy())
        base=i+1-len(block)//2
        np.savez_compressed(folder/f'{base:05}_{i:05}.npz',rows=src.s[base:i+1],
                            grey=grey.reshape(-1,2,192,192),heat=np.concatenate(heat).reshape(-1,2,6,96,96))
        block.clear()
        if i%960==959 or i+1==src.n:
            print('local',i+1,time.time()-start,flush=True)


def center_reads(src):
    """Manually rechecked center/visibility, used only to select a search window."""
    import csv
    center=np.full((src.n,2,2),np.nan)
    flag=np.full((src.n,2),'',dtype='<U12')
    path=src.out/'centers.csv'
    if path.exists():
        index={int(f):i for i,f in enumerate(src.frame)}
        with path.open(encoding='utf-8-sig') as fp:
            for p in csv.DictReader(fp):
                i=index[int(p['frame'])]
                if src.pts[i]!=int(p['pts']):
                    raise ValueError('wrong exposure')
                side='LR'.index(p['foot'])
                flag[i,side]=p['visibility']
                if p['x']:
                    center[i,side]=float(p['x']),float(p['y'])
    return center,flag


# Native pixel grid at half-resolution. The origin convention is shared with locations().
GRID=np.mgrid[:96,:96][::-1].transpose(1,2,0).copy().astype('f')*2+.5


def peaks_in(field,weight):
    # Vectorized over local alternative maps, with a local centroid around the mode.
    b=len(field)
    row=np.arange(b)
    mode=(field*weight).reshape(b,-1).argmax(1)
    yy,xx=np.divmod(mode,96)
    yy=np.clip(yy[:,None]+np.arange(-3,4),0,95)
    xx=np.clip(xx[:,None]+np.arange(-3,4),0,95)
    prob=field[row[:,None,None],yy[:,:,None],xx[:,None,:]]
    mass=prob.astype('f')**4
    total=mass.sum((1,2))+1.e-9
    xy=np.stack([(mass.sum(1)*xx).sum(1),(mass.sum(2)*yy).sum(1)],1)
    return xy*2/total[:,None]+.5,prob.max((1,2))


def sample(field, points):
    return cv2.remap(field,points.astype('f'),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def blade_pair(heat,center,ankle,radius,other,ref,grey):
    """Score finite segments, not lines. A short runner seen end-on is permissible."""
    field=heat[3:5]
    heatline=heat[5]
    otherdist=norm(other-center)
    scale=max(25,radius)
    ys,xs=np.mgrid[:96,:96]
    d=norm(GRID-center)
    penalty=np.maximum(0,d-scale*.78)/(.26*scale)
    if otherdist<2*scale:
        penalty+=np.clip((d-norm(GRID-other)+otherdist*.04)/(.22*scale),0,3)
    weight=np.exp(-.5*penalty**2)
    cand=[]
    for z in field:
        val=z*weight
        val=np.where(val==cv2.dilate(val,np.ones((9,9),np.uint8)),val,0)
        ind=np.argsort(val.ravel())[-4:][::-1]
        cand.append(GRID.reshape(-1,2)[ind])
    a,b=cand
    u=np.repeat(a,4,axis=0)
    v=np.tile(b,(4,1))
    t=np.linspace(.04,.96,13,dtype='f')
    path=u[:,None]+(v-u)[:,None]*t[None,:,None]
    line=sample(heatline,(path-.5)/2)
    raw=np.stack([sample(f,((q-.5)/2)[:,None])[:,0] for f,q in zip(field,(u,v))],-1)
    evid=np.stack([sample(f*weight,((q-.5)/2)[:,None])[:,0] for f,q in zip(field,(u,v))],-1)
    length=norm(u-v)
    mid=(u+v)*.5
    dist=norm(mid-center)/scale
    logp=(evid.sum(1)+.32*evid.min(1)+line.mean(1)*1.3
          -1.2*np.maximum(0,length/scale-1.25)-1.2*np.maximum(0,dist-.56)
          -.5*np.maximum(.34-length/scale,0)-.42*np.maximum(.27-dist,0))
    if np.isfinite(ref).all():
        logp-=.46*(norm(u-ref[0])+norm(v-ref[1]))/scale
    k=logp.argmax()
    z=np.stack([u[k],v[k]])
    # Integrate over the weak local mode, ignoring nearby alternate endpoints.
    for g,p in enumerate(z):
        x,y=np.clip(np.round((p-.5)/2),3,92).astype(int)
        region=np.s_[y-3:y+4,x-3:x+4]
        w=field[g][region]**5
        if w.sum()>1e-6:
            z[g]=(GRID[region]*w[:,:,None]).sum((0,1))/w.sum()
    return z,np.r_[raw[k],line[k].mean(),line[k].min(),logp[k]-np.partition(logp,-2)[-2]]


def steel_test(grey,heat,z,center):
    """Small normal correction on a dark ridge outside the boot. Never extend its ends."""
    span=norm(z[1]-z[0])
    unit=(z[1]-z[0])/max(1.,span)
    normal=np.array([-unit[1],unit[0]])
    normal*=1 if np.dot(center-z.mean(0),normal)<0 else -1
    line=z[0]+np.linspace(.06,.94,19)[:,None]*(z[1]-z[0])
    steps=np.arange(-11,12,.5)
    xy=line[None]+steps[:,None,None]*normal
    intensity=sample(grey,xy).astype('f')
    # Score a line against both flanks, including finite web openings.
    ridge=(.5*(intensity[:-14]+intensity[14:])-intensity[7:-7])
    ridges=np.sort(ridge,axis=1)[:,3:-3].mean(1)
    mask=sample(heat[0],(xy[7:-7]-.5)/2).mean(1)
    plaus=sample(heat[5],(xy[7:-7]-.5)/2).mean(1)
    off=steps[7:-7]
    best=np.argmax(np.minimum(45,ridges)+plaus*21-1.6*np.abs(off)-12*mask)
    ridge_strength=ridges[best]
    shift=off[best]
    blend=np.clip((ridge_strength-2)/12,0,.87)
    if span<21:
        blend*=.25
    return z+normal*(shift*blend),np.array([ridge_strength,shift,mask[best],plaus[best]])


def contours_at(heat,center,other,ankle,scale,force):
    """Instance boundary with competition only where a second shoe can be discriminated."""
    r=max(24,scale)
    binary=(heat[0]>.51).astype(np.uint8)
    delta=norm(GRID-center)
    if force and norm(other-center)<1.6*r:
        binary[delta>norm(GRID-other)+.06*r]=0
    binary[delta>r*.95]=0
    cc,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    eligible=[p for p in cc if cv2.contourArea(p)>max(8,.011*r*r)]
    if not eligible:
        return np.empty((0,2)),0.
    pick=max(eligible,key=lambda p:cv2.contourArea(p)**.5+2*min(
        0,cv2.pointPolygonTest(p,tuple((center-.5)*.5),True)))
    outline=cv2.approxPolyDP(pick,.71,True).reshape(-1,2)
    return outline*2+.5,cv2.contourArea(pick)*4


def local_evidence(src):
    state=src.saved('layout')
    if str(state['reads_sha'])!=digest(src.out/'reads.csv'):
        raise ValueError('changed native reads')
    def zeros(*sz):
        return np.zeros((src.n,2,*sz),dtype='f')
    centers,ankles,axes=zeros(2),zeros(2),zeros(2,2)
    strength=zeros(8)
    ridge=zeros(4)
    counts=zeros().astype(np.int32)
    boundaries=[]
    origins=state['origin']
    rc=0
    start=time.time()
    for data,_ in detail_blocks(src):
        k=len(data['rows'])
        part=slice(rc,rc+k)
        np.testing.assert_array_equal(data['rows'],src.s[part])
        heat=data['heat'].astype('f')/255.
        hh=heat.reshape(-1,6,96,96)
        size=np.clip(src.height[part]*.165,28,144)
        local=(state['target'][part]-origins[part]).reshape(-1,1,1,2).astype('f')
        scale=np.repeat(size,2)[:,None,None].astype('f')
        w=np.exp(-.5*(norm(GRID-local)/(.32*scale+2))**2)
        cm,cq=peaks_in(hh[:,1],w)
        cm=np.where((cq>.32)[:,None],cm,local[:,0,0])
        w2=np.exp(-.5*(norm(GRID-cm[:,None,None])/(.56*scale+1))**2)
        an,aq=peaks_in(hh[:,2],w2)
        centers[part]=cm.reshape(k,2,2)+origins[part]
        ankles[part]=an.reshape(k,2,2)+origins[part]
        strength[part,:,0]=cq.reshape(k,2)
        strength[part,:,1]=aq.reshape(k,2)
        for j in range(k):
            i=rc+j
            for g in range(2):
                org=origins[i,g]
                u=centers[i,g]-org
                other=centers[i,1-g]-org
                ank=ankles[i,g]-org
                ref=state['reads'][i,g]-org
                ht=heat[j,g]
                gr=data['grey'][j,g]
                split=(strength[i,:,0].min()>.45 and norm(other-u)>.39*size[j])
                outline,area=contours_at(ht,u,other,ank,size[j],split)
                boundaries.append(outline+org)
                counts[i,g]=len(outline)
                strength[i,g,2]=area/(size[j]**2)
                z,info=blade_pair(ht,u,ank,size[j],other,ref,gr)
                strength[i,g,3:]=info
                axes[i,g],ridge[i,g]=steel_test(gr,ht,z,u)
                axes[i,g]+=org
        rc+=k
        if rc%960==0 or rc==src.n:
            print('evidence',rc,time.time()-start,flush=True)
    assert rc==src.n
    src.save('evidence',center=centers,ankle=ankles,blade=axes,strength=strength,
             ridge=ridge,outline=np.vstack(boundaries).astype('f'),counts=counts,
             parent=digest(src.out/'layout.npz'))


def pair_flow(im,after,samples,seed):
    """Bidirectional LK consistency at the boot and all along the runner."""
    params=dict(winSize=(19,19),maxLevel=2,criteria=(3,24,.015),minEigThreshold=.00016)
    p=samples.astype('f')
    q,ok,err=cv2.calcOpticalFlowPyrLK(im,after,p,seed.astype('f'),
                                  flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**params)
    back,ok2,_=cv2.calcOpticalFlowPyrLK(after,im,q,p.copy(),
                                       flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**params)
    valid=(ok[:,0]>0)&(ok2[:,0]>0)&(p.min(1)>2)&(p.max(1)<189)&(q.min(1)>2)&(q.max(1)<189)
    fb=norm(back-p)
    quality=np.where(valid,np.exp(-.5*((fb/1.6)**2+(err[:,0]/23)**2)),0.)
    return q,quality


def boot_flow(src):
    layout=src.saved('layout')
    obs=src.saved('evidence')
    center=obs['center']
    local=layout['origin']
    lines=obs['blade'].copy()
    anchor=np.isfinite(layout['reads'][...,0,0])&np.isin(layout['labels'],
        ['source_recheck','turn_points','grip_points','profile','toe_turns','blade_endpoints'])
    lines[anchor]=layout['reads'][anchor]
    t=np.linspace(0,1,9)[None,None,:,None]
    base=lines[:,:,:1]*(1-t)+lines[:,:,1:] * t
    mid=center[:,:,None,:]
    delta=(mid-base[:, :,4:5])*.35
    points=np.concatenate([base,base+delta,base+2*delta,mid,obs['ankle'][:,:,None,:]],2)
    pred=np.zeros((src.n,2,2,points.shape[2],2),np.float32)
    q=np.zeros(pred.shape[:-1],np.float32)
    start=time.time()
    i=0
    cv2.setNumThreads(1)
    for path in sorted((src.out/'detail').glob('?????_?????.npz')):
        data=load(path)
        np.testing.assert_array_equal(data['rows'],src.s[i:i+len(data['rows'])])
        for img in data['grey']:
            if not src.cut[i]:
                for g in range(2):
                    for direction,(a,b,left,right) in enumerate(((i-1,i,prev,img),(i,i-1,img,prev))):
                        u=points[a,g]-local[a,g]
                        initial=u+np.clip((center[b,g]-local[b,g])-(center[a,g]-local[a,g]),-12,12)
                        flow,quality=pair_flow(left[g],right[g],u,initial)
                        pred[b,g,direction]=flow+local[b,g]
                        q[b,g,direction]=quality
            i+=1
            prev=img
    src.save('flow',quality=q,points=points.astype('f'),transport=pred,
             parent=digest(src.out/'evidence.npz'))
    print('flow',src.n,time.time()-start,flush=True)


def line_cloud(heat,center,other,scale,old,ankle):
    """Recover the projected *extent* when both endpoint peaks hit a single dark tip."""
    h=heat[5]
    mask=(h>.31)
    if mask.sum()<6:
        return old,np.zeros(4)
    pts=GRID[mask]
    w=h[mask].astype(float)**3
    d=norm(pts-center)
    w*=np.exp(-np.minimum(30,(np.maximum(0,d/scale-.65)/.16)**2))
    if norm(other-center)<1.6*scale:
        w*=np.exp(-np.minimum(30,(np.maximum(0,(d-norm(pts-other))/scale)/.14)**2))
    if w.sum()<1.6:
        return old,np.zeros(4)
    for j in range(2):
        mu=w@pts/w.sum()
        delta=pts-mu
        cov=(delta.T*w)@delta/w.sum()
        eig,vec=np.linalg.eigh(cov)
        along=delta@vec[:,1]
        cross=delta@vec[:,0]
        if j==0:
            w*=1/(1+(cross/4)**4)
    order=along.argsort()
    lo,hi=np.interp(w.sum()*np.array([.04,.96]),np.cumsum(w[order]),along[order])
    seg=mu+np.outer([lo-1.,hi+1.],vec[:,1])
    sim=norm(old-seg).sum()-norm(old-seg[::-1]).sum()
    if abs(sim)<.18*scale:
        sim=norm(seg[0]-ankle)-norm(seg[1]-ankle)
    if sim>0:
        seg=seg[::-1]
    return seg,np.array([np.sqrt(eig[0]),np.sqrt(eig[1]),np.average(h[mask],weights=w),
                         norm(mu-center)/scale])


def measure_extent(src):
    layout=src.saved('layout')
    ev=src.saved('evidence')
    cloud=np.zeros_like(ev['blade'])
    score=np.zeros((src.n,2,8),np.float32)
    for data,base in detail_blocks(src):
        for j,mat in enumerate(data['heat']):
            i=base+j
            for g in (0,1):
                org=layout['origin'][i,g]
                center,other=ev['center'][i,[g,1-g]]-org
                scale=np.clip(src.height[i]*.165,26,147)
                hm=mat[g].astype('f')/255
                old=ev['blade'][i,g]-org
                z,info=line_cloud(hm,center,other,scale,old,ev['ankle'][i,g]-org)
                steel,details=steel_test(data['grey'][j,g],hm,z,center)
                cloud[i,g]=steel+org
                score[i,g]=np.r_[info,details]
    src.save('extent',cloud=cloud,score=score,parent=digest(src.out/'evidence.npz'))


BOOT=('unresolved','seen','partial','occluded','out','inferred')
STEEL=('unresolved','measured','uncertain','propagated','reviewed')
JOINT=('unresolved','detected','fused','propagated','reviewed')


def runs(mask,cut):
    active=np.asarray(mask,bool)
    start=np.flatnonzero(active & (cut | np.r_[True,~active[:-1]]))
    end=np.flatnonzero(active & np.r_[cut[1:] | ~active[1:],True])
    return zip(start,end)


def body_chain(src,state,boot,center,ankle,strength):
    q=state['person'].copy()
    h=src.height
    # Score upper-chain swaps independently of the knee swap. Sides survive a turn
    # through a small projected shoulder width, unlike an abrupt simultaneous flip.
    motion=state['spin'].any(1)|state['flight']
    cost=np.column_stack([np.zeros(src.n),1.18-.6*(state['order']>=7)])
    trans=np.zeros((src.n-1,2,2))
    for a,b,scale,w in [(5,6,.098,1.),(11,12,.067,.84),(7,8,.19,.25),(9,10,.28,.17)]:
        v=q[:,a,:2]-q[:,b,:2]
        vector=np.stack([v,-v],1)
        trans+=transition_for(vector,h,scale,4)*w
    trans*=np.where(motion[:-1]|motion[1:],.12,1.)[:,None,None]
    swap=viterbi(cost,trans,src.cut).astype(bool)
    for a in [1,3,5,7,9,11]:
        q[swap,a:a+2]=q[swap,a:a+2][:,::-1]
    joint=np.where(q[:,:,2]>.20,1,0).astype(np.uint8)
    # A localized shoe prevents reattaching a leg to a hand, without pretending
    # a visible blade is the location of an occluded ankle.
    for g in (0,1):
        p=q[:,15+g]
        near=norm(p[:,:2]-center[:,g])<.128*h
        reliable=(strength[:,g,1]>.40)&(norm(ankle[:,g]-center[:,g])<.122*h)
        visible=(boot[:,g]==1)|(boot[:,g]==2)
        same=norm(ankle[:,g]-ankle[:,1-g])<h*.031
        wrong=norm(ankle[:,g]-center[:,g])>norm(ankle[:,g]-center[:,1-g])
        prior_sep=norm(state['person'][:,15,:2]-state['person'][:,16,:2])
        reliable &= ~(same&(wrong|((prior_sep>.045*h)&near)))
        reliable &= ~(near&(p[:,2]>.70)&(norm(p[:,:2]-ankle[:,g])>.068*h)&(boot[:,g]==2))
        use=reliable&visible
        agree=norm(p[:,:2]-ankle[:,g])<.045*h
        weight=np.where(~near | ~agree,.92,.43)
        p[use,:2]+=weight[use,None]*(ankle[use,g]-p[use,:2])
        p[use,2]=np.maximum(p[use,2]*agree[use],strength[use,g,1])
        joint[use,15+g]=2
        joint[(~near&~reliable)|~visible,15+g]=0
        # Foreshortening or a missing knee cannot justify an overlong shin.
        joint[norm(p[:,:2]-q[:,13+g,:2])>.43*h,13+g]=0
    joint[(state['visibility']=='cropped').all(1)]=0
    joint[(state['visibility']=='dissolve').all(1)]=0
    # Isolated displacement unsupported by either adjacent exposure.
    xy=q[:,:,:2]
    halfway=(xy[2:]+xy[:-2])*.5
    error=norm(xy[1:-1]-halfway)/h[1:-1,None]
    spans=norm(xy[2:]-xy[:-2])/h[1:-1,None]
    limit=np.array([.054]*5+[.065]*2+[.11]*2+[.18]*2+[.068]*2+[.115]*2+[.16]*2+[.22]*6)
    isolated=(error>limit)&(error>spans*1.15)&(q[1:-1,:,2]<.72)
    isolated&=~(src.cut[1:-1]|src.cut[2:])[:,None]
    isolated&=~motion[1:-1,None]
    joint[1:-1][isolated]=0
    for j in range(17):
        for a,b in runs(joint[:,j]==0,src.cut):
            if b-a>1 or a==0 or b==src.n-1 or src.cut[a] or src.cut[b+1]:
                continue
            left,right=xy[a-1,j],xy[b+1,j]
            if norm(right-left)>(b-a+2)*h[a]*.14:
                continue
            if j>=15 and (boot[a:b+1,j-15]>=3).any():
                continue
            xy[a:b+1,j]=np.linspace(left,right,b-a+3)[1:-1]
            joint[a:b+1,j]=3
    q[joint==0,:2]=np.nan
    q[(joint==0)|(joint==3),2]=0
    return q,joint,swap


def audit_qualifications(src):
    import csv
    flag=np.full((src.n,2),'',dtype='<U16')
    review=np.full((src.n,2,2,2),np.nan)
    role=np.full((src.n,2),-1,np.int8)
    idx={int(f):j for j,f in enumerate(src.frame)}
    path=src.out/'qualification.csv'
    if path.exists():
        with path.open(encoding='utf-8-sig') as fp:
            for row in csv.DictReader(fp):
                i=idx[int(row['frame'])]
                if src.pts[i]!=int(row['pts']):
                    raise ValueError('review on a duplicate or wrong source frame')
                g='LR'.index(row['foot'])
                flag[i,g]=row['decision']
                if row['tail_x']:
                    review[i,g]=np.array([float(row[k]) for k in
                                  ('tail_x','tail_y','front_x','front_y')]).reshape(2,2)
                if row['role']:
                    role[i,g]=int(row['role'])
    return flag,review,role


def robust_extents(src,obs,state,extent,flags,review):
    raw=obs['blade'].copy()
    alt=extent['cloud']
    score=extent['score']
    q=obs['strength']
    size=src.height[:,None]
    dist=norm(raw[:,:,1]-raw[:,:,0])
    delta=norm(alt-raw).mean(2)
    rr=norm(alt[:,:,1]-alt[:,:,0])
    axis_ok=((score[:,:,0]<4.8)&(score[:,:,1]>4)&(score[:,:,2]>.42)
             &(score[:,:,3]>.105)&(score[:,:,3]<.71)&(rr<.258*size))
    use=axis_ok&((dist<.044*size)|(q[:,:,3:5].min(2)<.32)|(dist>rr*1.56))
    # Reject vertical spill up the white boot from an end-on view.
    suspect=(dist<.061*size)&(rr>dist*1.9)&(rr>.079*size)&(delta>.041*size)
    use&=~suspect
    near=(delta<.019*size)&axis_ok&~use
    raw[near]=raw[near]*.70+alt[near]*.30
    raw[use]=alt[use]
    ridges=np.where(use,score[:,:,4],obs['ridge'][:,:,0])
    # Preserve competing raw annotations. A weak or disputed endpoint does
    # not displace a pair of strong independent image responses.
    direct=state['reads']
    error=norm(raw-direct).max(2)
    trusted=np.isin(state['labels'],['source_recheck','grip_points','turn_points',
                        'profile','blade_endpoints','toe_turns','new_pairs'])
    good=(error<=np.clip(size*.019,6,14))&trusted
    good&=~np.isin(flags,['reject','hidden','unresolved','short','partial'])
    raw[good]=.43*raw[good]+.57*direct[good]
    checked=np.isfinite(review[...,0,0])
    raw[checked]=review[checked]
    return raw,ridges,good|checked,suspect,use


def boot_status(src,state,obs,flags):
    c=obs['center']
    h=src.height[:,None]
    q=obs['strength']
    target=state['target']
    loc=norm(c-target)
    quality=q[:,:,0]
    hit=((quality>.46)&(q[:,:,2]>.085)&(obs['counts']>3)&(loc<.093*h))
    seen=(hit&(quality>.64)&(q[:,:,2]>.19)&(q[:,:,2]<1.68)&(loc<.062*h))
    status=np.where(seen,1,np.where(hit,2,0)).astype(np.uint8)
    pair=norm(c[:,0]-c[:,1])/h[:,0]
    shared=pair<.045
    cost=quality+.12*state['stance_hint']+.1*state['match'][:,:,2]-.8*loc/h
    cost+=np.where(state['front'][:,None]==np.arange(2),.55,0.)
    cost+=np.isfinite(state['reads'][...,0,0])*.16
    cost-=np.isin(state['visibility'],['hidden','cropped'])*1.
    cost-=(flags=='hidden')*1.5
    loser=1-cost.argmax(1)
    idx=np.arange(src.n)
    status[(pair<.106)&(status==1).all(1)]=2
    status[idx[shared],loser[shared]]=3
    status[(state['visibility']=='partial')&(status==1)]=2
    status[(state['visibility']=='hidden')|(flags=='hidden')]=3
    status[np.isin(state['visibility'],['cropped','dissolve'])]=4
    status[(flags=='partial')&(status==1)]=2
    status[flags=='unresolved']=0
    status[flags=='out']=4
    # Avoid crediting a new hit that jumps off both the person and surrounding shoes.
    jump=norm(c[1:-1]-.5*(c[2:]+c[:-2]))/h[1:-1]
    ok=~(src.cut[1:-1]|src.cut[2:])
    bad=(jump>.23)&ok[:,None]&(quality[1:-1]<.67)
    bad|=(jump>.41)&ok[:,None]&(norm(c[2:]-c[:-2])<h[1:-1]*.27)&(quality[1:-1]<.78)
    bad&=~np.isfinite(state['checked'][1:-1,:,0])
    status[1:-1][bad&(status[1:-1]<=2)]=0
    return status


def ambiguous_direction(src,z,status,confidence):
    """Flag short, end-on spans whose endpoints cannot be ordered reliably.

    Rotation through the camera direction can be real. Keep the two measured
    endpoints and their order, but do not treat them as reliable flow anchors.
    """
    v=z[:,:,1]-z[:,:,0]
    span=norm(v)
    present=status>0
    cos=(v[1:]*v[:-1]).sum(-1)/np.maximum(1.,span[1:]*span[:-1])
    reversed_pair=(~src.cut[1:,None]&present[1:]&present[:-1]&(cos<-.73))
    turning=np.zeros_like(present)
    turning[:-1]|=reversed_pair
    turning[1:]|=reversed_pair
    short=span<.09*src.height[:,None]
    weak=confidence<.20
    return (status==1)&((short&weak)|(turning&(short|weak)))


def track(src,events=None):
    st,ob,flow,ex=(src.saved(k) for k in ('layout','evidence','flow','extent'))
    for data,name in [(flow,'evidence'),(ex,'evidence'),(ob,'layout')]:
        if data['parent']!=digest(src.out/(name+'.npz')):
            raise ValueError('stale '+name)
    flag,review,role=audit_qualifications(src)
    boot=boot_status(src,st,ob,flag)
    center=ob['center'].copy()
    q=ob['strength']
    z,ridge,checked,suspect,cloud=robust_extents(src,ob,st,ex,flag,review)
    h=src.height[:,None]
    span=norm(z[:,:,1]-z[:,:,0])
    dist=norm(z.mean(2)-center)
    plausible=(span>.025*h)&(span<.25*h)&(dist<.145*h)&(dist>.012*h)
    edge=(q[:,:,5]>.50)&(q[:,:,6]>.26)
    finite=(q[:,:,3:5].min(2)>.37)&(q[:,:,7]>.028)
    status=np.where(plausible&(edge|cloud),2,0).astype(np.uint8)
    reliable=(edge&finite&(ridge>4)&~suspect&plausible&(boot==1)&(q[:,:,0]>.70)
              &(q[:,:,2]<1.44)&(span>.050*h)&(q[:,:,5]>.59))
    status[reliable]=1
    status[checked]=4
    status[(boot==0)|(boot>=3)]=0
    status[np.isin(flag,['short','partial','reject'])&(status>0)]=2
    status[flag=='no_axis']=0
    status[~plausible&~checked]=0
    shared=seam_conflicts(src,z,status,q[:,:,0],boot,center)
    turns,direction_q=direction(src,st,ob,z,status,boot,checked)
    ambiguous=ambiguous_direction(src,z,status,direction_q)
    status[ambiguous]=2
    # Transport a *finite* segment and require support along its length.
    # Use image-driven motion on adjacent exposures. Ignore duplicate PTS and cuts.
    base=flow['points'][:,:,:9]
    moved=flow['transport'][:,:,:,:9]
    weights=flow['quality'][:,:,:,:9]
    residual=np.full((src.n,2,2),np.nan,dtype='f')
    predictions=np.full((src.n,2,2,2,2),np.nan,dtype='f')
    trust=np.zeros((src.n,2,2),np.float32)
    for k,offset in enumerate((-1,1)):
        prior=np.roll(status,-offset,axis=0)
        cand=np.isin(prior,[1,4])&(weights[:,:,k].mean(2)>.38)
        for i,g in zip(*np.where(cand)):
            a=i+offset
            u=base[a,g]
            v=moved[i,g,k]
            w=weights[i,g,k]
            ok=w>.35
            if ok.sum()<5 or w[:3].max()<.3 or w[-3:].max()<.3:
                continue
            t=np.array([np.ones(9),np.linspace(-.5,.5,9)]).T
            model=np.linalg.lstsq(t*w[:,None],(v-u)*w[:,None],rcond=None)[0]
            r=norm(t@model-(v-u))
            if np.median(r[ok])>2.2 or np.max(r[ok])>6:
                continue
            line=z[a,g]+(t@model)[[0,-1]]
            if turns[a,g]:
                line=z[a,g]+(t@model)[[8,0]]
            if norm(line.mean(0)-center[i,g])>.135*h[i,0]:
                continue
            trust[i,g,k]=w.mean()
            predictions[i,g,k]=line
            residual[i,g,k]=norm(z[i,g]-line).max()
    for i,g in zip(*np.where(trust.max(2)>0)):
        conf=trust[i,g]
        p=predictions[i,g]
        direct=status[i,g]
        if direct in (1,4):
            use=(residual[i,g]<np.clip(h[i]*.018,4,11))&np.isfinite(residual[i,g])
            if use.any() and direct!=4:
                z[i,g]=.68*z[i,g]+.32*np.average(p[use],axis=0,weights=conf[use])
        elif conf.min()>.46 and norm(p[0]-p[1]).max()<np.clip(h[i,0]*.019,5,11):
            if (boot[i,g] in (1,2) and not flag[i,g] and not ambiguous[i,g]
                    and st['visibility'][i,g]!='hidden'):
                z[i,g]=p.mean(0)
                status[i,g]=3
    # Conservatively interpolate a very short boot gap only, never through a cut.
    for g in range(2):
        for a,b in runs(boot[:,g]==0,src.cut):
            if b-a>1 or a==0 or b+1==src.n or src.cut[a] or src.cut[b+1]:
                continue
            if boot[a-1,g]!=1 or boot[b+1,g]!=1 or np.any(flag[a:b+1,g]!=''):
                continue
            left,right=center[a-1,g],center[b+1,g]
            mid=np.linspace(left,right,b-a+3)[1:-1]
            if norm(right-left)>.20*h[a,0] or np.max(norm(st['target'][a:b+1,g]-mid))>.075*h[a,0]:
                continue
            center[a:b+1,g]=mid
            boot[a:b+1,g]=5
    # A predicted point and an accepted visual observation remain separate fields.
    body,joints,swapped=body_chain(src,st,boot,center,ob['ankle'],q)
    hands,changed=grip_hands(src,events,st,body,joints,boot,z,status,center)
    # A strong line score cannot resolve a conflict with reliable adjacent
    # material points by itself. Keep the raw response and lower its grade.
    conflict=((trust>.55)&(residual>np.maximum(12,h[:,:,None]*.032))).any(2)
    status[(status==1)&conflict]=2
    counts,outlines=qualified_outlines(src,ob,boot,center)
    boot[(boot==1)&(counts==0)]=2
    status[(status==1)&(counts==0)]=2
    ambiguous|=ambiguous_direction(src,z,status,direction_q)
    status[ambiguous]=2
    z[status==0]=np.nan
    center[~np.isin(boot,[1,2,5])]=np.nan
    hint=np.where(st['stance_hint'],1,-1).astype(np.int8)
    hint[st['spin'][:,::-1]|st['grip']|st['flight'][:,None]]=0
    hint[st['spin']]=1
    hint[role>=0]=role[role>=0]
    src.save('tracks',body=body[:,:17].astype('f'),joint=joints[:,:17],boot=boot,center=center,
             outline=outlines,counts=counts,
             hand_foot=hands,hand_change=changed,flow_conflict=conflict,
             reversed=turns,direction_score=direction_q,direction_ambiguous=ambiguous,
             shared=shared,extent_used=cloud,
             blade=z,steel=status,role_hint=hint,upper_swap=swapped,lower_swap=st['order']>=7,
             flow_residual=residual,flow_quality=trust,flow_prediction=predictions,
             evidence=digest(src.out/'evidence.npz'),flags=flag,review=review,
             boot_codes=BOOT,steel_codes=STEEL,joint_codes=JOINT)
    print('boot',np.bincount(boot.flatten()),'steel',np.bincount(status.flatten()),'upper',swapped.sum())


def adaptive(src):
    """Match the training magnification in distant shots. Map back to native pixels."""
    st=src.saved('layout')
    ids=np.where(src.height<360)[0]
    pred=[]
    model=restore(src)
    factors=np.clip(src.height/483,.265,.82)
    images=[]
    def flush():
        h=infer(model,images)
        pred.append((h*255).round().byte().cpu().numpy())
        images.clear()
    for i,im in zip(ids,src.images(ids)):
        for x,y in st['origin'][i]:
            m=factors[i]
            tr=np.array([[m,0,x+95.5*(1-m)],[0,m,y+95.5*(1-m)]])
            images.append(cv2.warpAffine(im,tr,(192,192),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP))
        if len(images)>=48:
            flush()
    if images:
        flush()
    vals=np.concatenate(pred).reshape(-1,2,6,96,96) if pred else np.empty((0,2,6,96,96),np.uint8)
    src.save('magnified',index=ids,factors=factors,heat=vals,parent=digest(src.out/'layout.npz'))
    print('adaptive',len(ids))


def detail_blocks(src):
    """Use a tapered response at the magnified crop boundary."""
    mx=src.saved('magnified') if (src.out/'magnified.npz').is_file() else None
    if mx is not None and mx['parent']!=digest(src.out/'layout.npz'):
        raise ValueError('regenerate magnified responses')
    idx={} if mx is None else {i:j for j,i in enumerate(mx['index'])}
    for path in sorted((src.out/'detail').glob('?????_?????.npz')):
        data=load(path)
        base=int(path.stem.split('_')[0])
        np.testing.assert_array_equal(data['rows'],src.s[base:base+len(data['rows'])])
        for j,mat in enumerate(data['heat']):
            i=base+j
            if i not in idx:
                continue
            scale=mx['factors'][i]
            gp=((GRID-95.5)/(scale*2)+47.5).astype('f')
            w=np.clip((46-abs(gp-47.5).max(2))/10,0,1)
            for g in range(2):
                view=mx['heat'][idx[i],g]
                crop=np.stack([sample(m,gp) for m in view])
                # Retain agreement with the native texture; magnified input is
                # correlated and has no new independent pixels.
                factor=np.clip(.60+(crop[1].max().item()-mat[g,1].max().item())/360,.21,.9)
                mat[g]=np.rint(mat[g]*(1-w*factor)+crop*factor*w)
        yield data,base


def direction(src,st,obs,z,status,boot,check):
    """Infer a directed segment. Tail/pick order can be ambiguous even for a strong line."""
    n=src.n
    h=src.height
    legs=legs_from(st['person'])
    swap=np.zeros((n,2),bool)
    confidence=np.zeros((n,2),np.float32)
    for g in (0,1):
        tip=legs[:,g,2:4,:2].mean(1)
        heel=legs[:,g,4,:2]
        footprint=tip-heel
        signal=legs[:,g,2:,2].mean(1)
        signal*=np.minimum(1,norm(footprint)/(.11*h))
        v=z[:,g,1]-z[:,g,0]
        span=norm(v)
        u=v/np.maximum(1.,span[:,None])
        agreement=(u*footprint).sum(1)/np.maximum(1.,norm(footprint))
        heelbias=norm(z[:,g,1]-obs['ankle'][:,g])-norm(z[:,g,0]-obs['ankle'][:,g])
        strength=obs['strength'][:,g]
        # Both endpoints have their own classifier. An undirected line fit is weaker.
        keep=(strength[:,3:5].min(1)**2*.94+np.minimum(1,strength[:,7])* .29
              +agreement*signal*1.12
              +np.clip(heelbias/(.08*h),-1,1)*.67*strength[:,1])
        keep=np.clip(keep,-1.8,2.1)
        locked=check[:,g]&(status[:,g]>0)
        keep[locked]=12.
        confidence[:,g]=np.clip(abs(keep)/2,0,1)
        cost=np.stack([np.zeros(n),keep],1)
        valid=(status[:,g]>0)&np.isin(boot[:,g],[1,2])
        cut=src.cut.copy()|~valid
        cut[1:]|=~valid[:-1]
        d=(u[1:]*u[:-1]).sum(1)
        slow=~(st['spin'][:,g]|st['spin'][:,1-g]|st['flight'])
        projected=np.clip((span/h-.022)/.064,0,1)
        link=np.minimum(projected[1:],projected[:-1])*np.where(slow[1:],3.8,1.28)
        transition=link[:,None,None]*(1-d[:,None,None]*np.array([[1,-1],[-1,1]]))
        swap[:,g]=valid&(viterbi(cost,transition,cut)==1)
    z[swap]=z[swap,::-1,:]
    return swap,confidence


def seam_conflicts(src,z,st,quality,boot,center):
    """Do not report independent 2D evidence when both predictions followed one shoe."""
    gap=norm(center[:,0]-center[:,1])
    separation=norm(z[:,0].mean(1)-z[:,1].mean(1))
    shared=(separation<.035*src.height)&(gap<.16*src.height)&(st>0).all(1)
    keep=quality+.8*(st==4)+.3*(boot==1)
    for i in np.flatnonzero(shared):
        g=keep[i].argmin()
        if st[i,g]!=4:
            st[i,g]=0
    return shared


SIDES=((21,162,248),(251,144,17))
INK=(30,28,21)
# Keyed to enums above. Only the legend is rasterized once per type.
BOOT_CN=('待查','可见','局部','遮挡','出画','推断')
STEEL_CN=('缺测','检测','存疑','传播','复核')


def colored_line(image,start,end,color,kind=1,thick=1):
    a,b=np.rint([start,end]).astype(np.int32)
    if kind==1:
        cv2.line(image,a,b,INK,thick+2,cv2.LINE_AA)
        cv2.line(image,a,b,color,thick,cv2.LINE_AA)
        return
    for t in np.arange(0,1,9/max(1.,norm(b-a))):
        x=np.rint(a+(b-a)*t).astype('i')
        y=np.rint(a+(b-a)*min(1.,t+4/max(1.,norm(b-a)))).astype('i')
        cv2.line(image,x,y,INK,2,cv2.LINE_AA)
        cv2.line(image,x,y,color,1,cv2.LINE_AA)


def timecode(tick,base):
    ms=round(int(tick)*int(base[0])*1000/int(base[1]))
    minute,rest=divmod(ms,60000)
    return f'{minute:02d}:{rest//1000:02d}.{rest%1000:03d}'


def text_tile(label,color,w,sz=21):
    from PIL import Image,ImageDraw,ImageFont
    import os
    fontfile=os.environ.get('RINKSPACE_CJK_FONT','C:/Windows/Fonts/msyh.ttc')
    canvas=Image.new('RGB',(w,sz+14),tuple(reversed(INK)))
    pen=ImageDraw.Draw(canvas)
    pen.text((8,3),label,font=ImageFont.truetype(fontfile,sz),fill=tuple(reversed(color)))
    return np.ascontiguousarray(np.asarray(canvas)[:,:,::-1])


class Draw:
    def __init__(self,src):
        self.src=src
        self.tr=src.saved('tracks')
        self.layout=src.saved('layout')
        ob=src.saved('evidence')
        if self.tr['evidence']!=digest(src.out/'evidence.npz'):
            raise ValueError('stale tracks')
        self.polygon=self.tr['outline']
        self.ind=np.r_[0,self.tr['counts'].cumsum()]
        self.tiles={}
        self.legend=text_tile('二维识别    实线  刀刃可辨     虚线  存疑或传播     圆点  刀尾', (224,232,230),539,19)
        self.motion='motion_origin' in self.tr
        self.contacts='load_side' in self.tr
        if self.motion:
            self.legend=text_tile('实线 可辨    虚线 存疑    紫虚线 推断    空圈 仅定位', (224,232,230),539,19)
        self.head=np.hstack([text_tile(s,(220,233,229),478,23) for s in ('原画','二维识别')])

    def badge(self,i,g):
        tr=self.tr
        b=int(tr['boot'][i,g])
        a=int(tr['steel'][i,g])
        desc=STEEL_CN[a]
        if self.motion:
            code=int(tr['motion_origin'][i,g])
            if tr['merged'][i]:
                desc='重叠'
            elif tr['read_radius'][i,g]:
                desc='读点'
            elif tr['point_radius'][i,g]:
                desc='估点'
            elif self.contacts and np.isfinite(tr['border'][i,g,0]):
                desc='鞋缘'
            elif self.contacts and tr['profile_alert'][i,g]:
                desc='复核'
            elif code!=1:
                desc=('待查','实测','存疑','光流','内插','弧线','随手','跨圈','双足')[code]
        key=g,b,desc
        if key not in self.tiles:
            s=('左','右')[g]+'鞋 '+('重叠' if self.motion and tr['merged'][i] else BOOT_CN[b])+'   刀 '+desc
            self.tiles[key]=text_tile(s,SIDES[g],208,19)
        return self.tiles[key]

    def mark(self,im,i):
        layer=im.copy()
        tr=self.tr
        q=tr['body'][i]
        flag=tr['joint'][i]
        for a,b in [(5,6),(11,12),(5,11),(6,12),(5,7),(7,9),(6,8),(8,10),
                    (11,13),(12,14),(13,15),(14,16),(0,1),(0,2),(1,3),(2,4)]:
            if not flag[a] or not flag[b]:
                continue
            if self.motion and tr['merged'][i] and b>=15:
                continue
            color=SIDES[(b-11)%2] if b>=13 else (175,241,76)
            colored_line(layer,q[a,:2],q[b,:2],color,2 if 3 in (flag[a],flag[b]) else 1)
        for j,(x,y,_) in enumerate(q):
            if flag[j] and j>=5 and not (self.motion and tr['merged'][i] and j>=15):
                c=int(round(x)),int(round(y))
                cv2.circle(layer,c,3,INK,-1,16)
                cv2.circle(layer,c,2,(220,240,239),-1,16)
        for g in (0,1):
            color=SIDES[g]
            boot=tr['boot'][i,g]
            if self.motion:
                violet=(238,73,185)
                code=tr['motion_origin'][i,g]
                if self.contacts and np.isfinite(tr['border'][i,g,0]):
                    x,top,stop,_=tr['border'][i,g]
                    cv2.line(layer,(round(x),int(top)),(round(x),int(stop)-1),color,2,16)
                if tr['merged'][i]:
                    color=(177,180,176)
                if tr['center_origin'][i,g]:
                    pos=tuple(np.rint(tr['motion_center'][i,g]).astype(int))
                    cv2.drawMarker(layer,pos,violet,cv2.MARKER_CROSS,13,1,16)
                if code>=3:
                    colored_line(layer,*tr['motion_blade'][i,g],violet,2)
                if tr['point_radius'][i,g]:
                    point=tuple(np.rint(tr['support_point'][i,g]).astype(int))
                    radius=int(np.clip(tr['point_radius'][i,g],5,17))
                    cv2.circle(layer,point,radius,INK,2,16)
                    cv2.circle(layer,point,radius,color if tr['read_radius'][i,g] else violet,1,16)
            elif boot==5:
                cv2.drawMarker(layer,tuple(tr['center'][i,g].astype(int)),color,cv2.MARKER_CROSS,13,1,16)
            if boot not in (1,2):
                continue
            k=i*2+g
            boundary=self.polygon[self.ind[k]:self.ind[k+1]]
            inside=np.rint(boundary).astype('i')
            if len(inside)<3:
                cv2.circle(layer,tuple(np.rint(tr['center'][i,g]).astype(int)),4,color,1,16)
            else:
                if boot==1:
                    cv2.polylines(layer,[inside],True,color,1,16)
                else:
                    # A partial mask isn't a complete outline of the occluded boot.
                    for u,v in zip(inside[::2],inside[1::2]):
                        cv2.line(layer,u,v,color,1,16)
            a=tr['steel'][i,g]
            if self.motion:
                if code not in (1,2):
                    continue
                a=1 if code==1 and not (self.contacts and tr['profile_alert'][i,g]) else 2
            if a:
                start,end=tr['motion_blade' if self.motion else 'blade'][i,g]
                if a in (1,4):
                    colored_line(layer,start,end,color)
                    if self.contacts and not tr['motion_ordered'][i,g]:
                        continue
                    p=tuple(np.rint(start).astype('i'))
                    cv2.circle(layer,p,3,INK,-1,16)
                    cv2.circle(layer,p,2,color,-1,16)
                else:
                    colored_line(layer,start,end,(195,200,192) if a==3 else color,2)
        return layer

    def label(self,im,i,r,motion=False):
        src=self.src
        suffix='M' if motion else 'P'
        stamp=timecode(src.t.pts[r],src.t.time_base)
        token=f'{stamp}    F{src.t.frame[r]}    {src.shot[i]}    A / {suffix}'
        if self.motion:
            stage='A3' if self.contacts else 'A2'
            token=f'{stamp}    F{src.t.frame[r]}    {src.shot[i]}    {stage} / {suffix}'
            im[55:88,1363:1902]=self.phase_tile(i)
        im[982:1020,20:452]=INK
        cv2.putText(im,token,(29,1009),cv2.FONT_HERSHEY_DUPLEX,.645,(233,239,236),1,16)
        for g in (0,1):
            x=20+216*g
            im[1021:1054,x:x+208]=self.badge(i,g)
        im[18:51,1363:1902]=self.legend
        return im

    def phase_tile(self,i):
        phase=self.tr['phase_cn'][i]
        feet=self.tr['role_hint'][i]
        role='、'.join(('左','右')[k] for k in range(2) if feet[k]==1)
        info=('支撑提示  '+role) if role else '支撑未指定'
        if phase=='腾空':
            info='双刀离冰'
        if self.tr['merged'][i]:
            info='双鞋重叠   不分配可见轮廓'
        if self.contacts:
            who={'L':'左支撑','R':'右支撑','?':'承重待定','both':'双刀接触',
                 'none':'膝支撑' if phase=='膝滑' else '双刀离冰'}[self.tr['load_side'][i]]
            state=['待定','离冰','触冰']
            src={'sequence':'推断','unclear':'存疑','review':'复看',
                 'knee':'膝滑','grasp':'握持','air':'腾空'}[self.tr['decision_source'][i]]
            info=f'{who}    左{state[feet[0]+1]}  右{state[feet[1]+1]}    {src}'
        key=phase,info
        if key not in self.tiles:
            self.tiles[key]=text_tile(f'{phase}     {info}',(231,222,196),539,19)
        return self.tiles[key]

    def focus(self,raw,marked,i,r):
        # A supplementary full-program diagnostic view, synchronized with the
        # two uncut full-frame tracks. Identical transforms on each comparison.
        page=np.empty_like(raw)
        page[:]=INK
        box=self.src.box[i]
        width=max(box[2]-box[0]+96,(box[3]-box[1]+84)*.91,330)
        cx,cy=(box[:2]+box[2:])/2
        scale=min(2.1,925/width)
        tr=np.array([[scale,0,477-cx*scale],[0,scale,532-cy*scale]])
        page[:,:954]=cv2.warpAffine(raw,tr,(954,1080),borderValue=INK)
        page[:37,964:]=self.head
        for g in (0,1):
            center=self.layout['target'][i,g]
            p=self.tr['motion_center' if self.motion else 'center'][i,g]
            if np.isfinite(p).all():
                center=p
            width=np.clip(self.src.height[i]*.365,94,316)
            scale=473./width
            tr=np.column_stack([np.eye(2)*scale,236-scale*center])
            top=39+g*520
            for x,img in [(964,raw),(1445,marked)]:
                page[top:top+473,x:x+473]=cv2.warpAffine(img,tr,(473,473),borderValue=INK)
            page[top+477:top+510,965:1173]=self.badge(i,g)
        stamp=timecode(self.src.t.pts[r],self.src.t.time_base)
        page[1020:1067,15:434]=INK
        if self.motion:
            page[14:47,16:555]=self.phase_tile(i)
            page[53:86,16:555]=self.legend
        cv2.putText(page,f'{stamp}   F{self.src.t.frame[r]}   {self.src.shot[i]}',(24,1051),
                    cv2.FONT_HERSHEY_DUPLEX,.77,(235,240,240),1,16)
        return page


def review_paths(review,name,motion_rate):
    return review/(name+'.mp4'),review/(name+f'_{float(motion_rate):g}Hz.mp4')


def mux_review(src,streams,audio,dest,length):
    import subprocess
    from fractions import Fraction
    out=dest.with_suffix('.part.mp4')
    args=['ffmpeg','-loglevel','error','-nostdin','-y']
    for video in streams:
        args+=['-i',str(video)]
    base=Fraction(*map(int,src.t.time_base))
    if audio:
        args+=['-ss',f'{float(base*int(src.t.pts[0])):.9f}','-t',f'{float(length):.9f}','-i',str(audio)]
    for i,_ in enumerate(streams):
        args+=['-map',f'{i}:v:0']
    args+=['-c:v','copy','-video_track_timescale',str(base.denominator)]
    if audio:
        args+=['-map',f'{len(streams)}:a:0','-c:a','aac','-b:a','192k']
    for k,name in enumerate(('2D - full frame','Source - full frame','Boots - paired close view')[:len(streams)]):
        args+=['-metadata:s:v:'+str(k),'handler_name='+name,'-disposition:v:'+str(k),'default' if k==0 else '0']
    subprocess.run(args+['-movflags','+faststart',str(out)],check=True)
    out.replace(dest)


def review_schedule(src):
    from .exposure_body_review import motion_output_schedule
    t=src.t
    take=np.searchsorted(src.frame,t.exposure_frame)
    np.testing.assert_array_equal(src.frame[take],t.exposure_frame)
    np.testing.assert_array_equal(src.shot[take],t.shot)
    order,ticks=motion_output_schedule(t)
    return take,order,ticks


def film(src,review,name,audio):
    import av
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory
    from fractions import Fraction
    from rinkspace.review.exposure_review import review_writer
    review.mkdir(parents=True,exist_ok=True)
    draw=Draw(src)
    t=src.t
    base=tuple(map(int,t.time_base))
    with av.open(str(src.video)) as f:
        rate=f.streams.video[0].base_rate
        size=(f.streams.video[0].width,f.streams.video[0].height)
    if size!=(1920,1080):
        raise ValueError('review canvas requires a 1080p source')
    motion=Fraction(*map(int,t.motion_rate))
    take,order,ticks=review_schedule(src)
    paths=review_paths(review,name,motion)
    with TemporaryDirectory(dir=review,prefix='encode-') as folder:
        files=[Path(folder)/(str(k)+'.mp4') for k in range(5)]
        with ExitStack() as stack:
            writers=[stack.enter_context(review_writer(p,size,time_base=base,rate=rate if k<2 else motion,
                                                            cq=17 if k in (0,2) else 18)) for k,p in enumerate(files)]
            next_state=0
            queued={}
            start=time.time()
            for r,raw in enumerate(source_sequence(src.video,t.pts,t.time_base)):
                i=take[r]
                stamp=t.pts[r]-t.pts[0]
                mark=draw.mark(raw,i)
                writers[0](stamp,draw.label(mark.copy(),i,r))
                writers[1](stamp,raw)
                frame=int(t.frame[r])
                if frame in order:
                    queued[order[frame]]=(i,r,raw,mark)
                    while next_state in queued:
                        u,s,clean,overlay=queued.pop(next_state)
                        tick=ticks[next_state]
                        writers[4](tick,draw.focus(clean,overlay,u,s))
                        writers[2](tick,draw.label(overlay,u,s,True))
                        writers[3](tick,clean)
                        next_state+=1
                if r%500==0:
                    print('render',r,next_state,round(time.time()-start,1),flush=True)
            if next_state!=len(ticks) or queued or r+1!=len(t.frame):
                raise ValueError('incomplete render')
        mux_review(src,files[:2],audio,paths[0],int(stamp)*Fraction(*base)+1/rate)
        mux_review(src,files[2:],audio,paths[1],ticks[-1]*Fraction(*base)+1/motion)
    print('finished',paths,round(time.time()-start,1),flush=True)


def grip_hands(src,events,st,body,joint,boot,z,steel,center):
    """Reassociate wrists in reviewed holds. No synthetic wrist at the fitted blade."""
    hands=np.full((src.n,2),-1,np.int8)
    changed=np.zeros((src.n,2),np.uint8)
    if not events:
        return hands,changed
    if digest(events)!=str(st['events']):
        raise ValueError('different event intervals from layout')
    spec=json.loads(events.read_text('utf-8-sig'))
    for row in spec.get('grips',[]):
        a,b=row['frame_range']
        mask=(src.frame>=a)&(src.frame<=b)
        hands[mask,'LR'.index(row['hand'])]='LR'.index(row['side'])
    _,cand=fuse(src)
    for i,g in zip(*np.where(hands>=0)):
        foot=hands[i,g]
        h=src.height[i]
        k=9+g
        available=boot[i,foot] in (1,2)
        u=body[i,k,:2]
        c=center[i,foot]
        twin=norm(u-body[i,19-k,:2])<.035*h
        if available and norm(u-c)<.133*h and not (twin and hands[i,1-g]<0):
            continue
        if available:
            # Every alternative remains a real 2D detector response.
            candidates=cand[i,[0,1,4,5],k]
            elbow=cand[i,[0,1,4,5],k-2]
            d=norm(candidates[:,:2]-c)/h
            elbow_gap=norm(elbow[:,:2]-candidates[:,:2])/h
            choose=np.argmin(d+.25*np.maximum(0,elbow_gap-.23)-.045*candidates[:,2])
            if d[choose]<.134 and candidates[choose,2]>.132:
                body[i,k]=candidates[choose]
                joint[i,k]=2
                if elbow[choose,2]>.18 and elbow_gap[choose]<.30:
                    body[i,k-2]=elbow[choose]
                    joint[i,k-2]=2
                changed[i,g]=1
                continue
        if (available and norm(u-c)>.20*h) or (twin and hands[i,1-g]<0):
            joint[i,k]=0
            body[i,k]=[np.nan,np.nan,0.]
            changed[i,g]=2
            if norm(body[i,k-2,:2]-body[i,17-k,:2])<.04*h:
                joint[i,k-2]=0
                body[i,k-2]=[np.nan,np.nan,0.]
    # Same-image reviewed readings are distinguished from network responses.
    import csv
    path=src.out/'joints.csv'
    if path.exists():
        idx={int(f):j for j,f in enumerate(src.frame)}
        with path.open(encoding='utf-8-sig') as fp:
            for row in csv.DictReader(fp):
                i=idx[int(row['frame'])]
                if src.pts[i]!=int(row['pts']):
                    raise ValueError('bad joint timestamp')
                k=int(row['joint'])
                body[i,k]=[float(row['x']),float(row['y']),0.]
                joint[i,k]=4
    return hands,changed


def export_audit(src,review):
    """Keep original, duplicate, propagated and disputed measurements distinguishable."""
    import csv
    review.mkdir(parents=True,exist_ok=True)
    tr=src.saved('tracks')
    export_reacquisitions(src,tr,review)
    layout=src.saved('layout')
    take,order,ticks=review_schedule(src)
    t=src.t
    stamp=lambda j:timecode(src.pts[j],t.time_base)
    numeric=lambda x:round(float(x),2) if np.isfinite(x) else ''
    with (review/'clock_map.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['frame','source_time','pts','exposure','shot','motion_state','motion_ns',
                    'delay_ms','source_duplicate','motion_primary','motion_video_pts'])
        for r,i in enumerate(take):
            k=order.get(int(t.frame[r]))
            w.writerow([t.frame[r],timecode(t.pts[r],t.time_base),t.pts[r],src.frame[i],src.shot[i],
                        tr['motion_index'][i],tr['motion_ns'][i],t.delay_ms[r],int(t.exposure_frame[r]!=t.frame[r]),
                        int(k is not None),ticks[k] if k is not None else ''])
    with (review/'observations.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['frame','source_time','pts','shot','side','boot','steel','support_hint','center_x','center_y',
                    'ankle_source','ankle_x','ankle_y','tail_x','tail_y','front_x','front_y','visible_span_px',
                    'outline_vertices','old_read','original_endpoint_max_px','upper_exchange','lower_exchange',
                    'endpoint_order_changed','flow_conflict','flow_prev_px','flow_next_px','qualifier','reacquired',
                    'direction_ambiguous'])
        for i in range(src.n):
            for g in (0,1):
                b,a=tr['boot'][i,g],tr['steel'][i,g]
                z=tr['blade'][i,g]
                j=tr['joint'][i,15+g]
                diff=norm(z-layout['reads'][i,g]).max()
                rec=(not src.cut[i] and tr['boot'][i-1,g] not in (1,2) and b in (1,2))
                w.writerow([src.frame[i],stamp(i),src.pts[i],src.shot[i],'LR'[g],BOOT[b],STEEL[a],
                            int(tr['role_hint'][i,g]),*map(numeric,tr['center'][i,g]),JOINT[j],
                            *map(numeric,tr['body'][i,15+g,:2]),*map(numeric,z.flatten()),numeric(norm(z[1]-z[0])),
                            tr['counts'][i,g],layout['labels'][i,g],numeric(diff),
                            *[int(tr[key][i]) for key in ('upper_swap','lower_swap')],int(tr['reversed'][i,g]),
                            int(tr['flow_conflict'][i,g]),*map(numeric,tr['flow_residual'][i,g]),
                            tr['flags'][i,g],int(rec),int(tr['direction_ambiguous'][i,g])])
    rows=[]
    detected=np.isin(tr['boot'],[1,2])
    direct=np.isin(tr['steel'],[1,4])
    for g in (0,1):
        for title,bad in [('boot',~detected[:,g]),('steel',~direct[:,g]),
                          ('flow',tr['flow_conflict'][:,g]),('wrist',(tr['hand_foot'][:,g]>=0)&
                            (tr['joint'][:,9+g]==0))]:
            for a,b in runs(bad,src.cut):
                found=b+1<src.n and not src.cut[b+1]
                stream=tr['boot'] if title=='boot' else tr['steel']
                codes=BOOT if title=='boot' else STEEL
                reason='|'.join(codes[k] for k in np.unique(stream[a:b+1,g])) if title in ('boot','steel') else title
                rows.append([int(src.frame[a]),stamp(a),int(src.frame[b]),stamp(b),src.shot[a],'LR'[g],title,
                             b-a+1,reason,int(src.frame[b+1]) if found else '',stamp(b+1) if found else ''])
    with (review/'interruptions.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['first_frame','start','last_frame','end','shot','side','signal','exposures','flags',
                    'next_in_same_shot','next_time'])
        w.writerows(sorted(rows))
    # Data integrity and onset checks, with the original unweighted observations intact.
    np.testing.assert_array_equal(np.isfinite(tr['blade']).all((2,3)),tr['steel']>0)
    np.testing.assert_array_equal(np.isfinite(tr['center']).all(2),np.isin(tr['boot'],[1,2,5]))
    np.testing.assert_array_equal(np.isfinite(tr['body'][:,:,:2]).all(2),tr['joint']>0)
    assert not np.any((tr['steel']>0)&~detected)
    assert np.all(tr['steel'][tr['direction_ambiguous']]==2)
    assert not np.any((tr['steel']==3)&(tr['flow_quality'].min(2)<.46))
    assert not np.any(tr['flow_quality'][src.cut,:,0])
    assert not np.any(tr['flow_quality'][np.r_[src.cut[1:],True],:,1])
    z=tr['blade']
    v=z[:,:,1]-z[:,:,0]
    length=norm(v)
    def flips(v):
        a=norm(v)
        cos=(v[1:]*v[:-1]).sum(-1)/np.maximum(1.,a[:-1]*a[1:])
        ok=~src.cut[1:,None]&(cos<-.73)
        long=ok&(a[1:]>.09*src.height[1:,None])&(a[:-1]>.09*src.height[:-1,None])
        return dict(total=int(ok.sum()),long=int(long.sum()),long_frames=src.frame[1:][long.any(1)].tolist())
    def histogram(value,codes):
        return {c:int(np.sum(value==i)) for i,c in enumerate(codes)}
    def tally(mask):
        return dict(exposures=int(mask.sum()),boot=histogram(tr['boot'][mask],BOOT),
                    steel=histogram(tr['steel'][mask],STEEL),
                    conflict=int(tr['flow_conflict'][mask].sum()))
    reverse=tr['reversed']&~np.isin(tr['steel'],[0,3])
    pre=np.where(reverse[:,:,None],-v,v)
    comp=tr['flow_residual']
    good=direct[:,:,None]&(tr['flow_quality']>.55)&np.isfinite(comp)
    ms=tr['motion_ns']
    meta=dict(schema='image-tracks-audit.1',source=src.rec['source_sha256'],camera=src.rec['sha256'],
              time_base=t.time_base.tolist(),presentations=len(t.frame),exposures=src.n,
              motion_states=len(ticks),same_shot_intervals=int((~src.cut).sum()),unique_times=len(np.unique(ms)),
              clocks=dict(first_pts=int(t.pts[0]),last_pts=int(t.pts[-1]),delay_ms=np.unique(t.delay_ms).tolist()),
              full=tally(np.ones(src.n,bool)),shots={k:tally(src.shot==k) for k in np.unique(src.shot)},
              reacquisition_count=int((~detected[:-1]&detected[1:]&~src.cut[1:,None]).sum()),
              wrist_in_hold=histogram(tr['joint'][:,9:11][tr['hand_foot']>=0],JOINT),
              reviewed_joint_count=int((tr['joint']==4).sum()),
              person_joints=histogram(tr['joint'],JOINT),swap_upper=int(tr['upper_swap'].sum()),
              swap_lower=int(tr['lower_swap'].sum()),direction_pre=flips(pre),direction_post=flips(v),
              direct_flow_consistency={'n':int(good.sum()),
                   'p50_p95_px':np.nanpercentile(comp[good],[50,95]).round(3).tolist() if good.any() else []},
              direction_ambiguous=int(tr['direction_ambiguous'].sum()),
              single_point_axes=int(np.sum((tr['steel']>0)&(length<2))),
              propagated=int(np.sum(tr['steel']==3)),files={})
    for name in ('tracks.npz','layout.npz','detector.npz','scan.npz','evidence.npz','extent.npz',
                 'flow.npz','reads.csv','centers.csv','qualification.csv','joints.csv','appearance.pt','magnified.npz'):
        p=src.out/name
        if p.is_file():
            meta['files'][name]=digest(p)
    (review/'audit.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(meta['full'],meta['direction_post'],meta['direct_flow_consistency'],flush=True)


def validate_film(src,review,name):
    import av
    from fractions import Fraction
    t=src.t
    rate=Fraction(*map(int,t.motion_rate))
    _,order,ticks=review_schedule(src)
    base=Fraction(*map(int,t.time_base))
    result=[]
    for mode,path in enumerate(review_paths(review,name,rate)):
        expected=np.asarray(ticks if mode else t.pts-t.pts[0])
        decoded=[0]*(2+mode)
        audio_samples=0
        previous=-1
        last_audio=0.
        # Small luma samples from every decoded frame, not a decoded frame cache.
        thumbs=np.zeros((2,len(expected),28,50),np.uint8)
        with av.open(str(path)) as f:
            assert len(f.streams.audio)==1 and len(f.streams.video)==len(decoded)
            for st in f.streams.video:
                assert st.time_base==base and (st.width,st.height)==(1920,1080)
                st.thread_type='AUTO'
                st.thread_count=4
            for packet in f.demux():
                k=packet.stream.index
                for frame in packet.decode():
                    if packet.stream.type=='audio':
                        assert frame.pts>previous
                        audio_samples+=frame.samples
                        previous=frame.pts
                        last_audio=float(frame.pts*frame.time_base)+frame.samples/frame.sample_rate
                        continue
                    b=decoded[k]
                    if frame.pts!=expected[b]:
                        raise ValueError((path,k,b,frame.pts,expected[b]))
                    plane=frame.planes[0]
                    y=np.ndarray((frame.height,plane.line_size),np.uint8,buffer=plane)[:,:frame.width]
                    if y[::16,::16].std()<3:
                        raise ValueError(('blank',path,k,b))
                    if k<2:
                        thumbs[k,b]=y[84:980:32,100:1700:32]
                    decoded[k]+=1
        assert decoded==[len(expected)]*len(decoded)
        assert audio_samples>0 and abs(last_audio-float(expected[-1]*base))<.12
        dist=np.abs(thumbs[0].astype(np.int16)-thumbs[1]).mean((1,2))
        if dist.max()>9:
            raise ValueError(('different source?',dist.argmax(),dist.max()))
        res=dict(path=path.name,sha256=digest(path),video_frames=decoded,pts_errors=0,
                 audio_samples=audio_samples,clock=[base.numerator,base.denominator],
                 last_tick=int(expected[-1]),audio_end_s=round(last_audio,6),
                 matched_luma_mae_p50_p95_max=np.percentile(dist,[50,95,100]).round(3).tolist())
        result.append(res)
        print(res,flush=True)
    obj=dict(tracks=digest(src.out/'tracks.npz'),files=result)
    (review/'playback_check.json').write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')


def qualified_outlines(src,ob,boot,center):
    """Keep native outlines only where size and location agree with a single boot.
    Unresolved boundaries leave the center intact; never draw a synthetic boot.
    """
    accepted=np.zeros_like(ob['counts'])
    pos=0
    segments=[]
    for i,g in np.ndindex(boot.shape):
        end=pos+ob['counts'][i,g]
        polygon=ob['outline'][pos:end]
        pos=end
        if len(polygon)<3 or boot[i,g] not in (1,2):
            continue
        h=src.height[i]
        area=cv2.contourArea(polygon)
        diameter=np.max(np.ptp(polygon,axis=0))
        if (diameter>max(19,h*.285) or area>max(165,.040*h**2)
                or area<.0018*h**2 or cv2.pointPolygonTest(
                    polygon,tuple(center[i,g]),True)<-max(3,h*.018)):
            continue
        segments.append(polygon)
        accepted[i,g]=len(polygon)
    if pos!=len(ob['outline']):
        raise ValueError('outline offset mismatch')
    return accepted,np.vstack(segments) if segments else np.empty((0,2),np.float32)


def export_reacquisitions(src,tr,review):
    """Index the first fresh image response after every non-observation interval."""
    import csv
    rows=[]
    boot=tr['boot']
    for g in (0,1):
        seen=np.isin(boot[:,g],[1,2])
        for a,b in runs(~seen,src.cut):
            if b+1>=src.n or src.cut[b+1]:
                continue
            i=b+1
            k=1-g
            scale=src.height[i]
            c=tr['center'][i,g]
            ankle=norm(c-tr['body'][i,15+g,:2])/scale
            other=norm(c-tr['body'][i,15+k,:2])/scale
            close=norm(c-tr['center'][i,k])/scale
            adjacent=i+1<src.n and not src.cut[i+1] and seen[i+1]
            risk=[]
            if not adjacent:
                risk.append('single')
            if not np.isfinite(ankle):
                risk.append('ankle_occluded')
            if other+.025<ankle:
                risk.append('opposite_nearer')
            if close<.09:
                risk.append('overlap')
            if tr['flow_conflict'][i,g]:
                risk.append('flow')
            if boot[i,g]==2:
                risk.append('partial')
            if tr['steel'][i,g]==0:
                risk.append('blade_unresolved')
            if tr['counts'][i,g]==0:
                risk.append('no_outline')
            rows.append([src.frame[i],src.pts[i],timecode(src.pts[i],src.t.time_base),src.shot[i],
                         'LR'[g],timecode(src.pts[a],src.t.time_base),i-a,BOOT[boot[i,g]],
                         STEEL[tr['steel'][i,g]],int(adjacent),'|'.join(risk)])
    with (review/'reacquisitions.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['frame','pts','source_time','shot','foot','gap_first','gap_exposures','boot',
                    'steel','next_visible','risk'])
        w.writerows(sorted(rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("camera",type=Path)
    parser.add_argument("obs",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--review",type=Path)
    parser.add_argument("--events",type=Path)
    parser.add_argument("--name",default="image_tracks")
    parser.add_argument("--audio",type=Path)
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--motion-plan",type=Path)
    args=parser.parse_args()
    src=Source(args.camera,args.obs,args.out)
    if args.stage in ('material','motion'):
        from . import exposure_skate_motion as motion
        if args.baseline is None or args.motion_plan is None or args.events is None:
            parser.error('Specify --baseline, --events and --motion-plan')
        base,plan=motion.source_pair(args,src)
        if args.stage=='material':
            motion.measure(base,src)
        else:
            motion.enhance(base,src,args.events,plan,args.review)
    elif args.stage=='detect':
        detect(src,args.model)
    elif args.stage=='verify':
        validate_film(src,args.review,args.name)
    elif args.stage=='audit':
        export_audit(src,args.review)
    elif args.stage=='film':
        film(src,args.review,args.name,args.audio)
    elif args.stage=='adaptive':
        adaptive(src)
    elif args.stage=='track':
        track(src,args.events)
    elif args.stage=='extent':
        measure_extent(src)
    elif args.stage=='flow':
        boot_flow(src)
    elif args.stage=='measure':
        local_evidence(src)
    elif args.stage=='detail':
        detail(src,args.events)
    elif args.stage=='negatives':
        negatives(src)
    elif args.stage=='scan':
        scan(src)
    elif args.stage=='train':
        train(src)
    elif args.stage=='patches':
        boot_chips(src)
    else:
        raise ValueError(args.stage)


if __name__=="__main__":
    main()
