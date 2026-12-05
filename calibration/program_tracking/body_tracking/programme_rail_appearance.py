"""Read a visible portion of steel using the programme's source-marked material."""
import json
import cv2
import numpy as np
from .action_clip_input import _official_frames,_sha256
from .programme_seed import read_binding,write_packet,log


def strips(gray,segments,cuff,extent):
    a,b=segments[:,0],segments[:,-1];v=b-a
    length=np.linalg.norm(v,axis=1);axis=v/length[:,None].clip(.01)
    normal=np.stack((-axis[:,1],axis[:,0]),1)
    normal*=np.where(((a+b-2*cuff)*normal).sum(1)>=0,1.,-1.)[:,None]
    step=np.clip(.021*extent,1.1,3.1)
    across=step*np.array([-8.,-5.,-3.,-1.65,-.8,0,.8,1.65,3.,5.,8.])
    along=np.linspace(.11,.89,9)
    coords=(a[:,None,None]+along[None,:,None,None]*v[:,None,None]+
            normal[:,None,None]*across[None,None,:,None])
    surf=cv2.remap(gray,coords[:,:,:,0].reshape(-1,99).astype('float32'),
                   coords[:,:,:,1].reshape(-1,99).astype('float32'),cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REPLICATE).reshape(-1,9,11).astype(np.float32)
    centre=surf[:,:,5:6];rel=surf-centre
    med=np.median(surf,axis=1);scatter=np.mean(abs(surf-med[:,None]),axis=1)
    features=np.concatenate((med/255.,np.mean(rel,axis=1)/45.,np.median(rel,axis=1)/45.,
                        scatter/40.,np.mean(abs(np.diff(surf,axis=1)),axis=1)/35.),axis=1)
    return np.ascontiguousarray(features,np.float32)


def data(reg,out,path,materials,event_path):
    rec,clock,offsets,names=read_binding(reg);folder=path.with_suffix('')
    manual=json.loads(materials.read_text(encoding='utf8'));ev=json.loads(event_path.read_text(encoding='utf8'))
    promoted={(s['pts'],s['foot']) for s in manual.get('reviewed_source',{}).get('promote_to_fit',[])}
    records=manual['samples']+manual.get('reviewed_source',{}).get('additional',[])+manual.get('full_fit',[])+ev.get('held_out_steel',[])
    checks=[s['pts'] for s in records if s.get('role')=='check' and (s['pts'],s['foot']) not in promoted]
    with np.load(out/'subject_review/named_steel_flow.npz') as z:
        np.testing.assert_array_equal(z['pts'],clock);traced=z['curve'];weight=z['quality'].copy()
        if str(z['material_sha256'])!=_sha256(materials):raise ValueError('Named steel changed')
    for pt in checks:weight[abs(clock-pt)<.28*12800]=0
    features=[];targets=[];shots=[]
    rng=np.random.default_rng(714)
    for name,lo,hi in zip(names,offsets[:-1],offsets[1:]):
        ids=np.flatnonzero(weight[lo:hi].max(1)>.49)
        if not len(ids):continue
        with np.load(folder/(name+'.npz')) as z:boots=z['skate6_uv']
        for i,(pt,img) in zip(ids,_official_frames(rec['source']['path'],clock[lo+ids])):
            gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            for f in np.flatnonzero(weight[lo+i]>.49):
                boot=boots[i,f];seg=traced[lo+i,f,[0,-1]];delta=seg[1]-seg[0];size=np.linalg.norm(delta)
                if size<7:continue
                extent=max(12.,np.linalg.norm(boot[3]-boot[5]),1.15*np.linalg.norm(boot[0]-boot[4]))
                axis=delta/size;n=np.array([-axis[1],axis[0]])
                centre=seg.mean(0);neg=[];pos=[]
                for _ in range(8):
                    u=np.sort(rng.uniform([-.5,.05],[-.05,.5]))
                    pos.append(centre+u[:,None]*delta+rng.normal(0,.65)*n)
                for side in (-1,1):
                    for fr in (.042,.075,.12,.20,.29,.40):
                        off=side*max(3.4,extent*fr)*rng.uniform(.86,1.15)
                        u=np.sort(rng.uniform([-.54,.03],[-.04,.54]))
                        neg.append(centre+u[:,None]*delta+(off+rng.uniform(-.24,.24)*u*size)[:,None]*n)
                neg.append(boot[[1,2]])
                all_lines=np.stack(pos+neg)
                features.extend(strips(gray,all_lines,boot[0],extent));targets.extend([1]*len(pos)+[0]*len(neg));shots.extend([name]*len(all_lines))
    return np.asarray(features),np.asarray(targets,np.int32),np.asarray(shots)


def train(features,targets):
    cv2.setRNGSeed(3981)
    tree=cv2.ml.RTrees_create();tree.setMaxDepth(8);tree.setMinSampleCount(10)
    tree.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,40,0))
    tree.train(features,cv2.ml.ROW_SAMPLE,targets)
    return tree


def score(tree,x):
    votes=tree.getVotes(x,0)
    column=int(np.flatnonzero(votes[0]==1)[0]);return votes[1:,column]/votes[1:].sum(1).clip(1)


def candidates(tree,gray,boot,other):
    rail=boot[3:];v=rail[2]-rail[0];L=np.linalg.norm(v)
    extent=max(L,1.16*np.linalg.norm(boot[0]-rail[1]),12.)
    if L<8 or (rail[:,0]<2).all() or (rail[:,0]>1917).all() or (rail[:,1]<2).all() or (rail[:,1]>1077).all():return []
    axis=v/L;n=np.array([-axis[1],axis[0]])
    if n@(rail[1]-boot[0])<0:n=-n
    dist,tilt=np.meshgrid(np.linspace(-.33,.33,15),np.linspace(-.80,.80,11));dist=dist.ravel();tilt=tilt.ravel()
    u=np.array([[-.40,-.06],[-.17,.17],[.06,.40]])
    ref=np.stack([np.interp(u+.5,[0,.5,1],c) for c in rail.T],axis=-1)
    pts=ref[None]+(dist[:,None,None]*extent+tilt[:,None,None]*u[None]*L)[:,:,:,None]*n
    x=strips(gray,pts.reshape(-1,2,2),boot[0],extent)
    prob=score(tree,x).reshape(-1,3)
    other_side=other[5]-other[3];mid=pts.mean(2)
    k=((mid-other[3])*other_side).sum(2)/(other_side@other_side+.01)
    away=np.linalg.norm(mid-other[3]-k.clip(0,1)[:,:,None]*other_side,axis=2)
    own=abs((mid-rail[1])@n)
    prob*=1-.75*np.clip((own-away)/(extent*.18),0,1)
    ordered=np.sort(prob,axis=1)
    rank=.44*ordered[:,2]+.40*ordered[:,1]+.16*ordered[:,0]-.12*(dist/.33)**2-.075*(tilt/.8)**2
    candidates=[]
    for _ in range(5):
        i=int(rank.argmax())
        if rank[i]<.28:break
        good=prob[i]>.84*max(.4,prob[i].max())
        if not good.any():break
        a,b=pts[i,np.flatnonzero(good)[0],0],pts[i,np.flatnonzero(good)[-1],1]
        candidates.append((np.linspace(a,b,5),rank[i],np.array([dist[i],tilt[i]])))
        rank[(abs(dist-dist[i])<.06)&(abs(tilt-tilt[i])<.24)]=-10
    return candidates


def measure(reg,out,path,materials,events):
    cv2.setNumThreads(1);x,y,shots=data(reg,out,path,materials,events);tree=train(x,y)
    rec,clock,offsets,names=read_binding(reg)
    curve=np.zeros((len(clock),2,5,2));quality=np.zeros((len(clock),2))
    for name,lo,hi in zip(names,offsets[:-1],offsets[1:]):
        with np.load(path.with_suffix('')/(name+'.npz')) as z:boots=z['skate6_uv']
        opts=[[],[]]
        neutral=(np.zeros((5,2)),.40,np.zeros(2))
        for i,(_,img) in enumerate(_official_frames(rec['source']['path'],clock[lo:hi])):
            gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            for f in (0,1):
                opts[f].append([neutral]+candidates(tree,gray,boots[i,f],boots[i,1-f]))
        for f in (0,1):
            tables=opts[f];best=np.array([r[1] for r in tables[0]]);back=[]
            for prev,now in zip(tables[:-1],tables[1:]):
                left=np.stack([r[2] for r in prev]);right=np.stack([r[2] for r in now])
                step=abs(left[:,None]-right[None]);cost=1.8*step[:,:,0]+.35*step[:,:,1]
                cost[:,0]=.16;cost[0]=.16;cost[0,0]=0
                v=best[:,None]-cost;back.append(v.argmax(0));best=v.max(0)+[r[1] for r in now]
            i=int(best.argmax());path_idx=[i]
            for prev in reversed(back):i=prev[i];path_idx.append(i)
            for i,(options,k) in enumerate(zip(tables,reversed(path_idx))):
                if not k:continue
                line,conf,_=options[k];curve[lo+i,f]=line
                quality[lo+i,f]=np.clip((conf-.42)/.44,0,1)
        log(out,'native_steel_appearance',shot=name,accepted=int((quality[lo:hi]>0).sum()))
    write_packet(path.with_suffix('')/'steel_appearance.npz',pts=clock,quality=quality,curve=curve,
                 source_sha256=rec['source']['sha256'],parameter_sha256=_sha256(path),material_sha256=_sha256(materials))
