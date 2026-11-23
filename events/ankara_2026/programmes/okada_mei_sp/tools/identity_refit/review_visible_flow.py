"""Compare both saved models against withheld patch centres on the source clock."""
import numpy as np
import cv2
from visible_motion_pixels import PARENT, OUT, project_model
from runner_image_review import WORK, digest, write
from joint_review import SourceVideo, meta


def stats(x):
    if not len(x):return dict(samples=0)
    return dict(samples=len(x),median=float(np.median(x)),p95=float(np.percentile(x,95)),p99=float(np.percentile(x,99)),
                max=float(x.max()),over10=int((x>10).sum()),over24=int((x>24).sum()),over50=int((x>50).sum()))


def read():
    with np.load(OUT/'source_motion.npz') as z:
        orig=z['uv'];flow=z['flow'][:,:,1];votes=z['votes'][:,:,1];raw=z['observations'];shot=z['shot'];pts=z['pts']
        assert str(z['parent_sha256'])==digest(PARENT/'candidate.npz')
    key=digest(OUT/'candidate.npz');path=OUT/'source_readback.npz'
    reuse=False
    if path.exists():
        with np.load(path) as z:
            reuse=str(z['candidate'])==key
            if reuse:uv=z['uv'];world=z['world']
    if not reuse:
        uv,world=project_model(OUT)
        np.savez_compressed(path,candidate=key,uv=uv,world=world,pts=pts)
    with np.load(PARENT/'pixel_errors.npz') as z: boot=np.isfinite(z['boot']);steel=np.isfinite(z['steel'])
    with np.load(WORK/'visible_programme'/'visible_observations.npz') as z:overlap=z['affected'].astype(bool)
    # A shoe point covered in the reference view cannot supply an identified material displacement.
    near=(orig[:,47:]>=0).all(-1)&(orig[:,47:]<[1920,1080]).all(-1)
    exposed=np.stack([boot,boot,boot,steel,steel,steel],2).reshape(len(pts),12)&np.repeat(~overlap,6,axis=1)&near
    good=(votes>=3)&(shot[1:,None]==shot[:-1,None])
    good[:,:47]&=(np.minimum(raw[1:,:,2],raw[:-1,:,2])>2)&(np.linalg.norm(np.diff(raw[:,:,:2],axis=0)-flow[:,:47],axis=-1)<6)
    good[:,47:]&=exposed[1:]&exposed[:-1]
    groups=dict(shoulders=[5,6],elbows=[7,8],wrists=[9,10],knees=[13,14],ankles=[15,16],fingers=np.arange(17,47),
                left_boot=np.arange(47,50),left_steel=np.arange(50,53),right_boot=np.arange(53,56),right_steel=np.arange(56,59))
    du=[np.diff(v,axis=0) for v in (orig,uv)]
    error=[np.linalg.norm(v-flow,axis=2) for v in du]
    def measure(active):
        return {name:{tag:stats(e[:,sel][good[:,sel]&active[:,None]]) for tag,e in zip(('previous','current'),error)} for name,sel in groups.items()}
    rows=measure(np.ones(len(pts)-1,bool))
    shots={str(s):measure(shot[:-1]==s) for s in np.unique(shot)}
    picks=[(83.54,9),(157.4,7),(157.4,9),(70.96,16),(63.48,9)]
    for name in ('elbows','wrists','knees','left_steel','right_steel'):
        group=np.asarray(groups[name]);i,j=np.unravel_index(np.argmax(np.where(good[:,group],error[1][:,group],-1)),(len(flow),len(group)))
        picks.append((float(pts[i]/12800),int(group[j])))
    source=SourceVideo(meta['source']['path'],(1,12800));panels=[];records=[]
    for sec,j in picks:
        i=np.argmin(abs(pts/12800-sec))
        rec=dict(seconds=sec,joint=j,patch_displacement=flow[i,j].tolist(),votes=int(votes[i,j]),eligible=bool(good[i,j]),
                 previous_uv=orig[i:i+2,j].tolist(),current_uv=uv[i:i+2,j].tolist(),previous_px=float(error[0][i,j]),current_px=float(error[1][i,j]))
        records.append(rec)
        seq=[];source_xy=raw[i,j,:2] if j<47 else orig[i,j]
        ptsbox=np.concatenate((uv[i:i+2,j],orig[i:i+2,j],source_xy[None]))
        centre=ptsbox.mean(0)
        side=int(np.clip(np.ptp(ptsbox,axis=0).max()+140,220,800))
        left,top=np.clip((centre-side/2).round().astype(int),0,[1920-side,1080-side])
        for k in range(2):
            frame=source.read(int(pts[i+k]))[:,:,::-1].copy()
            crop=frame[top:top+side,left:left+side]
            crop=cv2.resize(crop,(238,238))
            for xy,col in ((orig[i+k,j],(200,70,230)),(uv[i+k,j],(0,240,40))):
                px=np.rint((xy-[left,top])*238/side).astype(int)
                cv2.circle(crop,tuple(px),5,col,2,cv2.LINE_AA)
            cv2.putText(crop,f'{sec+.02*k:.2f} #{j}',(5,20),0,.55,(0,0,0),3,cv2.LINE_AA)
            cv2.putText(crop,f'{sec+.02*k:.2f} #{j}',(5,20),0,.55,(255,255,255),1,cv2.LINE_AA)
            seq.append(crop)
        panels.append(np.concatenate(seq,axis=1))
    for tag,pan in [('reported',panels[:5]),('residual',panels[5:])]:
        cv2.imwrite(str(OUT/('visible_'+tag+'.jpg')),np.concatenate(pan,axis=0))
    h={}
    for tag,arr in zip(('previous','current'),(orig,uv)):
        h[tag]={}
        for name,sel in groups.items():
            if max(sel)>=47:continue
            diff=np.linalg.norm(arr[:,sel]-raw[:,sel,:2],axis=-1)
            h[tag][name]=stats(diff[raw[:,sel,2]>2])
    with np.load(OUT/'source_motion.npz') as z:previous_world=z['world']
    world_change={}
    for name,indices in dict(elbows=[18,19],wrists=[20,21],knees=[4,5],ankles=[7,8]).items():
        world_change[name]={}
        for tag,v in [('previous',previous_world),('current',world)]:
            a=np.linalg.norm(np.diff(v[:,indices],n=2,axis=0),axis=-1)
            world_change[name][tag]=dict(p95_model_m=float(np.percentile(a,95)),max_model_m=float(a.max()))
    multiframe={}
    for stride in (3,6):
        mask=np.lib.stride_tricks.sliding_window_view(good,stride,axis=0).all(-1)
        travel=np.lib.stride_tricks.sliding_window_view(flow,stride,axis=0).sum(-1)
        multiframe[str(stride)]={name:{tag:stats(np.linalg.norm((v[stride:]-v[:-stride]-travel)[:,sel],axis=-1)[mask[:,sel]])
                                   for tag,v in [('previous',orig),('current',uv)]} for name,sel in groups.items()}
    report=dict(previous=digest(PARENT/'candidate.npz'),current=key,source=digest(OUT/'source_motion.npz'),frames=len(pts),
                world_second_difference=world_change,multiframe=multiframe,
                comparisons=rows,shots=shots,registered_and_largest=picks and records,source_position=h,
                definition='Same-shot native 20 ms displacement residual against 3/4 cycle-consistent diagonal patches. Body additionally requires confident endpoints agreeing with the displacement to 6px. Footwear requires same-foot source contour or steel samples and excludes registered overlaps. Diagonal patches share image content with fit patches.')
    write(OUT/'visible_motion_review.json',report)
    for name,row in rows.items():print(name,[(r['over10'],r['over24'],round(r['max'],1)) for r in row.values()],flush=True)
    print('cases',[(r['seconds'],r['joint'],round(r['previous_px'],1),round(r['current_px'],1)) for r in records],flush=True)


if __name__=='__main__':read()
