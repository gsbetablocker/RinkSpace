"""Read low-contrast steel beyond the visible outsole, allowing the projected blade standoff to change."""
import numpy as np,cv2,sys
from concurrent.futures import ProcessPoolExecutor
from runner_mount_image import ROOT,WORK,OBS,project,read_json,SourceVideo,digest
def unit(v):
    return v/max(1e-6,np.linalg.norm(v))
def find_rail(gray,rail,sole,cuff):
    if not np.isfinite([rail,sole]).all() or not np.isfinite(cuff).all():return
    axis=unit(rail[-2]-rail[1]);extent=np.linalg.norm(rail[-1]-rail[0])
    if extent<24:return
    normal=axis[::-1]*[-1,1]
    if (sole.mean(0)-cuff)@normal<0:normal=-normal
    reach=(sole.mean(0)-cuff)@normal
    if reach<.20*extent:return
    center=rail.mean(0);offset=rail-center
    support=np.arange(9)[1:-1]
    # Distinct connected materials. Keep the projected longitudinal rocker, allow its mounting
    # separation and pitch to vary freely while measuring the photograph.
    ang,dt,dn=np.meshgrid(np.deg2rad([-22,-12,-6,0,6,12,22]),np.array([-.14,-.07,0,.07,.14])*extent,
        np.arange(.07,.365,.025)*extent,indexing='ij')
    ang=ang.ravel();dx=dt.ravel();gap=dn.ravel();cs=np.cos(ang);sn=np.sin(ang)
    rot=np.stack([cs,-sn,sn,cs],1).reshape(-1,2,2)
    orig=center-normal*((center-sole.mean(0))@normal)
    line=(offset@rot.transpose(0,2,1))+orig+dx[:,None,None]*axis+gap[:,None,None]*normal
    tangent=np.gradient(line,axis=1);tangent/=np.maximum(.01,np.linalg.norm(tangent,axis=-1,keepdims=True))
    no=tangent[...,::-1]*[-1,1];no*=np.where((no*normal).sum(-1,keepdims=True)>0,1.,-1.)
    def raw(xy):
        x,y=np.rint(xy).astype(int).transpose(2,0,1)
        return gray[np.clip(y,0,gray.shape[0]-1),np.clip(x,0,gray.shape[1]-1)].astype('f4')
    # Look for a coherent lower transition and actual material on its ice side.
    inside=raw(line-no*1.5);outside=raw(line+no*1.5);deep=raw(line+no*3.5);above=raw(line-no*3.5)
    edge=inside-outside
    pol=np.where(np.median(edge[:,support],axis=1)>0,1.,-1.)
    strength=np.clip(edge*pol[:,None],0,48)
    cont=np.mean(strength[:,support]>3.5,axis=1)
    band=np.abs((inside+outside-above-deep)*.5)
    # A painted stripe on the ice generally continues beyond both ends of the boot.
    ex=np.concatenate([line[:,:1]-tangent[:,:1]*extent*np.array([.12,.23,.35])[None,:,None],
                       line[:,-1:]+tangent[:,-1:]*extent*np.array([.12,.23,.35])[None,:,None]],axis=1)
    exn=np.concatenate([np.repeat(no[:,:1],3,1),np.repeat(no[:,-1:],3,1)],1)
    extension=abs(raw(ex-exn*1.5)-raw(ex+exn*1.5)).mean(1)
    # A real runner below an independently positioned outsole leaves a pair of mounts above it.
    # Sideways gradients in two connected support neighborhoods distinguish it from a shadow.
    sepline=sole[None]+np.zeros_like(line)
    mounts=[]
    for k in (2,6):
        post=line[:,k,None]+(sepline[:,k,None]-line[:,k,None])*np.array([.22,.36,.5,.64,.78])[None,:,None]
        def side(dx):
            return abs(raw(post+axis*(dx+1.4))-raw(post+axis*(dx-1.4))).mean(1)
        mounts.append(np.maximum.reduce([side(d*extent) for d in (-.05,0,.05)]))
    block=np.minimum(mounts[0],mounts[1])
    # A sole shadow can also be much darker than the actual metal. Require an ice-side background
    # which flattens out and encourage separated post openings; raw edge strength is saturated.
    evidence=np.median(strength[:,support],1)*.45+strength[:,support].mean(1)*.32+np.minimum(8,band[:,support].mean(1))*.2
    cost=evidence+cont*6+np.minimum(block,16)*.48-np.minimum(25,extension)*.43
    cost-=abs(gap/extent-.19)*8+abs(dx/extent)*4+abs(ang)*1.6
    eligible=(cont>=.70)&(block>=3)&(evidence>=5)
    if not eligible.any():return
    # Choose between coherent physical bands only. A sharp fragment of the black outsole
    # should never win this competition and then mask a dim but continuous steel runner.
    score=np.where(eligible,cost,-np.inf)
    # From the sole outwards, a second coherent narrow strip with mounting evidence
    # supersedes an inner edge. Search in one longitudinal neighborhood; this avoids
    # assigning the dark bottom of a white boot to a faint reflective blade underneath.
    trusted=eligible&(extension<evidence*.80)&(cont>=.84)&(cost>=max(9.,float(score.max())*.48))
    if trusted.any():
        depths=((line-sole[None])*normal).sum(-1)
        floor=np.percentile(depths[:,1:-1],20,axis=-1)
        outer=float(np.percentile(floor[trusted],94))
        score=np.where(eligible&(floor>=outer-.045*extent),cost,-np.inf)
    best=score.argmax()
    near=(np.linalg.norm(line[:,4]-line[best,4],axis=1)>.075*extent)&np.isfinite(score)
    margin=cost[best]-np.max(cost[near]) if near.any() else cost[best]
    return line[best],np.array([cont[best],evidence[best],block[best],extension[best],margin,gap[best]/extent,cost[best]])
def inputs():
    with np.load(ROOT/'wide_fit.npz') as z:rail=z['rail'];sole=z['sole'];pts=z['pts'];good=z['use']
    with np.load(OBS/'body_track_source.npz') as z:
        ids=z['model_joint_ids'].argsort(1);ank=np.take_along_axis(z['uv'],ids[:,:,None],axis=1)[:,15:]
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        vis=z['visible']&(z['role']==1)&(z['source_pair_overlap'][:,None]<.11);shots=z['shot_ids']
    return pts,rail,sole,ank,vis&good,shots
def segment(span):
    a,b=span;pts,rail,sole,ank,vis,_=inputs();v=SourceVideo(read_json(ROOT/'image_method.json')['source'],(1,12800))
    data=np.full((b-a,2,9,2),np.nan,'f4');quality=np.zeros((b-a,2,7),'f4')
    for i in range(a,b):
        im=cv2.cvtColor(v.read(int(pts[i])),cv2.COLOR_RGB2GRAY)
        for f in np.flatnonzero(vis[i]):
            found=find_rail(im,rail[i,f],sole[i,f],ank[i,f])
            if found is not None:data[i-a,f],quality[i-a,f]=found
    v.close();return data,quality
def run():
    pts,base,sole,ank,vis,shots=inputs();n=len(pts)
    with ProcessPoolExecutor(max_workers=4) as ex:items=list(ex.map(segment,[(i,min(n,i+600)) for i in range(0,n,600)]))
    u,q=(np.concatenate(k) for k in zip(*items))
    valid=(q[:,:,0]>=.70)&(q[:,:,1]>=5)&(q[:,:,2]>=3)&(q[:,:,6]>8)&(q[:,:,4]>=.8)
    # Compare a proposed blade in boot-centred coordinates at both neighboring exposures.
    delta=(u-sole).mean(2);length=np.linalg.norm(sole[:,:,-1]-sole[:,:,0],axis=-1)
    d=np.linalg.norm(np.diff(delta,axis=0),axis=-1)
    same=(shots[1:]==shots[:-1])[:,None]&(d<np.maximum(3.5,length[1:]*.07))&valid[1:]&valid[:-1]
    together=np.zeros_like(valid);together[1:]|=same;together[:-1]|=same
    use=valid&together
    np.savez_compressed(ROOT/'separated_steel.npz',pts=pts,rail=u,quality=q,use=use,source=digest(ROOT/'wide_fit.npz'))
    print('separate lower steel runs',int(use.sum()),flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:
        pts,rail,sole,ank,vis,_=inputs();i=np.searchsorted(pts,round(float(sys.argv[1])*12800));f=int(sys.argv[2])
        v=SourceVideo(read_json(ROOT/'image_method.json')['source'],(1,12800));g=cv2.cvtColor(v.read(int(pts[i])),cv2.COLOR_RGB2GRAY);v.close()
        hit=find_rail(g,rail[i,f],sole[i,f],ank[i,f]);print(hit)
