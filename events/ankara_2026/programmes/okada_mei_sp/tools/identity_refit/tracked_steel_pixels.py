"""Read frame-to-frame motion at original same-foot steel and leather boundaries."""
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from joint_review import SourceVideo,meta
from visible_motion_pixels import OUT,PARENT
from runner_image_review import digest


def start(src,good,guide,pts):
    global X,W,G,PTS,reader
    cv2.setNumThreads(1)
    X,W,G,PTS=src,good,guide,pts
    reader=SourceVideo(meta['source']['path'],(1,12800))


def measure(ids):
    rows=[]
    a=cv2.cvtColor(reader.read(int(PTS[ids[0]])),cv2.COLOR_RGB2GRAY)
    for i in ids:
        b=cv2.cvtColor(reader.read(int(PTS[i+1])),cv2.COLOR_RGB2GRAY)
        at=np.nonzero(W[i]);out=np.zeros((*W.shape[1:],2),'f4');weight=np.zeros(W.shape[1:],'f4')
        if len(at[0]):
            feet,kind,k=at;xy=X[i][at];u=G[i,feet];v=G[i+1,feet]
            nearest=np.linalg.norm(xy[:,None]-u,axis=-1).argmin(-1);pick=np.arange(len(xy))
            prediction=v[pick,nearest]-u[pick,nearest]
            tangent=u[:,5]-u[:,3]
            tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1)
            clusters=xy[:,None]+tangent[:,None]*np.array([-2.5,0,2.5],'f4')[None,:,None]
            old=clusters.reshape(-1,1,2).astype('f4')
            init=(clusters+prediction[:,None]).reshape(-1,1,2).astype('f4')
            opt=dict(winSize=(15,15),maxLevel=3,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                     criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.025))
            target,ok,e=cv2.calcOpticalFlowPyrLK(a,b,old,init,**opt)
            back,rev,_=cv2.calcOpticalFlowPyrLK(b,a,target,old.copy(),**opt)
            backerr=np.linalg.norm(back[:,0]-old[:,0],axis=-1)
            valid=(ok.ravel().astype(bool)&rev.ravel().astype(bool)&(backerr<1.2)&(e.ravel()<25)).reshape(-1,3)
            flow=(target-old).reshape(-1,3,2)
            med=np.median(flow,axis=1)
            consistent=valid&(np.linalg.norm(flow-med[:,None],axis=-1)<2.)
            count=consistent.sum(1);flowmean=(np.where(consistent[...,None],flow,0).sum(1)/np.maximum(1,count)[:,None]).astype('f4')
            location=xy+flowmean
            # The transported pixel must meet independently read material in the
            # next original frame. This rejects stable ice texture and reflections.
            nxt=X[i+1,feet,kind]
            match=np.linalg.norm(location[:,None]-nxt,axis=-1)
            match=np.where(W[i+1,feet,kind],match,1.e4)
            dist=match.min(-1)
            q=(count>=2)*np.exp(-.5*(dist/3.)**2)
            out[at]=np.nan_to_num(flowmean);weight[at]=np.nan_to_num(q)
        rows.append((out,weight));a=b
    return tuple(np.stack(v) for v in zip(*rows))


def build():
    with np.load(OUT/'source_raster.npz') as z:
        X=z['source'].astype('f4');W=z['use'];pts=z['pts'];assert str(z['reference'])==digest(PARENT/'candidate.npz')
    with np.load(OUT/'source_motion.npz') as z:
        guide=z['uv'][:,47:].reshape(len(pts),2,6,2).astype('f4');shot=z['shot']
    with np.load(PARENT/'visible_observations.npz') as z:overlap=z['affected']
    W&=~overlap.astype(bool)[:,:,None,None]
    F=np.zeros((len(pts)-1,*W.shape[1:],2),'f4');Q=np.zeros(F.shape[:-1],'f4')
    tasks=[]
    for s in dict.fromkeys(shot):
        ix=np.flatnonzero(shot==s)[:-1]
        tasks.extend(a for a in np.array_split(ix,max(1,(len(ix)+99)//100)) if len(a))
    with ProcessPoolExecutor(3,initializer=start,initargs=(X,W,guide,pts)) as pool:
        for i,(ids,(flow,weight)) in enumerate(zip(tasks,pool.map(measure,tasks))):
            F[ids]=flow;Q[ids]=weight
            if i%20==0:print('source shoe motion',i+1,len(tasks),flush=True)
    dst=OUT/'tracked_steel.pending.npz'
    np.savez_compressed(dst,flow=F,weight=Q,pts=pts,raster_sha256=digest(OUT/'source_raster.npz'))
    dst.replace(OUT/'tracked_steel.npz')


def transport_loss(m,project,material,origin,rotation):
    """Project the same local material twice, at the two measured exposure rows."""
    from visual_body_controls import T,rotate
    from joint_source_objective import index
    import torch
    with np.load(OUT/'tracked_steel.npz') as z:
        assert str(z['raster_sha256'])==digest(OUT/'source_raster.npz')
        flow=z['flow'];q=z['weight']
    ids=np.arange(q.shape[-1])[None,None,None,:]
    i,f,k,j=np.nonzero((q>.25)&(ids%3!=1))
    with np.load(OUT/'source_raster.npz') as z:src=z['source'][i,f,k,j]
    row=np.stack([src[:,1],src[:,1]+flow[i,f,k,j,1]])
    ii=index(i);fi=index(f);local=material[ii,fi,index(32*k+j)]
    tau=m.camera.readout_times(np.arange(len(m.pts)))/.02
    row=T((row.clip(0,1079)/1079.-.5)*np.stack([tau[i],tau[i+1]]))
    # Camera readout contributes to the observed flow even on a rigid static scene.
    callbacks=[]
    for step in (0,1):
        clock=i+step;at=index(clock);frac=row[step,:,None]
        neighbour=index((clock+np.where(row[step].cpu().numpy()>0,1,-1)).clip(0,len(m.pts)-1))
        def moving(o,r,at=at,neighbour=neighbour,weight=frac.abs()):
            a=o[at,fi]+rotate(r[at,fi],local)
            b=o[neighbour,fi]+rotate(r[neighbour,fi],local)
            return a+(b-a)*weight
        def midpoint(world,at=at):
            return project.proj(world[:,None]/project.ratio,at)[:,0]
        base=moving(origin,rotation)
        cpu=base.cpu().numpy()[:,None]/project.ratio
        camera=np.concatenate([m.camera.project(cpu[ix],clock[ix])[:,0] for ix in np.array_split(np.arange(len(clock)),100)])
        bias=T(camera)-midpoint(base)
        callbacks.append((moving,midpoint,bias))
    move=T(flow[i,f,k,j]);weights=T(q[i,f,k,j]);kind=index(k)
    group=index(i*4+f*2+k);ng=(len(m.pts)-1)*4
    mass=torch.zeros(ng,device='cuda').index_add_(0,group,weights)
    count=torch.zeros_like(mass).index_add_(0,group,torch.ones_like(weights))
    def consensus(residual):
        sums=residual.new_zeros((ng,2)).index_add_(0,group,residual*weights[:,None])
        average=sums/mass.clamp_min(1.e-6)[:,None]
        scatter=residual.new_zeros(ng).index_add_(0,group,((residual-average[group]).square().sum(-1)*weights))
        agreement=torch.exp(-scatter.detach()/mass.clamp_min(1.e-6)/15.)
        return average.norm(dim=-1),agreement
    def loss(origin,rotation):
        a,b=[project_f(move_f(origin,rotation))+bias for move_f,project_f,bias in callbacks]
        delta=b-a-move;residual=delta.norm(dim=-1)
        def term(weight):
            return ((torch.sqrt(1+(residual/3.)**2)-1)*18*weight).sum()/weight.sum().clamp_min(1)
        magnitude,agree=consensus(delta)
        reliable=((count>=2)&(mass>1.)).float()*agree
        # A foot with many texture samples cannot drown out the short visible
        # passage of the other foot. A coherent translation error is costly.
        e=(magnitude-2.5).clamp_min(0)
        penalty=e.square()*(1.+(e.detach()/5.).clamp(max=5))
        peak=(penalty.reshape(-1,2,2)*reliable.reshape(-1,2,2)).sum((0,1))/reliable.reshape(-1,2,2).sum((0,1)).clamp_min(1.)
        return .6*term(weights*(kind==0))+1.4*term(weights*(kind==1))+1.7*peak[0]+3*peak[1]
    with torch.no_grad():
        a,b=[project_f(move_f(origin,rotation))+bias for move_f,project_f,bias in callbacks]
        distance,agreement=consensus(b-a-move)
        high=((count>=2)&(mass>1)&(agreement>.45)&(distance>4.5)).reshape(-1,2,2).any(-1)
        high=high.cpu().numpy()
    return loss,np.vstack([high,high[-1:]])


if __name__=='__main__':build()
