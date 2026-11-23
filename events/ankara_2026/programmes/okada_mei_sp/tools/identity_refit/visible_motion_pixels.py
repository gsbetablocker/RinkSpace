"""Measure motion on successive original exposures at body, hand and skate landmarks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import warnings

import cv2
import numpy as np
from runner_image_review import WORK, digest
from single_motion_hands import HAND
from joint_review import SourceVideo, meta
from query_single_motion import ProgrammeMotion
from motion_overlay import moving_projection
from whole_camera_overlay import row_project
from calibration.program_tracking.body_tracking.rebuild_exposure_body import MovingBodyProjectionDomainError

PARENT=WORK/'blade_motion_polish'
OUT=WORK/'visible_flow'


def project_model(folder):
    m=ProgrammeMotion(folder)
    values=[];body=[];rotation=[]
    for ii in np.array_split(np.arange(len(m.pts)),100):
        times=m.pts[ii,None]/12800.+m.camera.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)
        tt=times.ravel()
        native,shoe,_=m.nodes(tt)
        state=m.ref.at(tt-m.start)
        coco=m.ref.world(state)['coco']
        xyz=np.concatenate((coco,native[:,25:],shoe.reshape(len(tt),12,3)),1).reshape(len(ii),5,-1,3)
        try:uv=moving_projection(m.camera,xyz,ii)['uv']
        except MovingBodyProjectionDomainError:uv=np.stack([row_project(m.camera,i,x)[0][:,:2] for i,x in zip(ii,xyz)])
        values.append(uv);body.append(native[2::5]*m.ref.binding.ratio)
    return np.concatenate(values),np.concatenate(body)


def init(source,positions):
    global reader,seed
    cv2.setNumThreads(1)
    reader=SourceVideo(source,(1,12800))
    seed=positions


def displacements(a,b,xy):
    # Two disjoint sets of patch centres. The centre and axial offsets fit the
    # motion, the diagonal offsets are retained for a separate image readback.
    pattern=np.array([[0,0],[-3,0],[3,0],[0,-3],[0,3],[-4,-4],[4,-4],[-4,4],[4,4]],'f4')
    pts=(xy[:,None]+pattern).astype('f4').reshape(-1,1,2)
    args=dict(winSize=(17,17),maxLevel=4,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,18,.02))
    q,ok,e=cv2.calcOpticalFlowPyrLK(a,b,pts,None,**args)
    rev,ok2,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**args)
    h,w=a.shape
    visible=(pts[:,0]>=7).all(1)&(pts[:,0]<[w-7,h-7]).all(1)&(q[:,0]>=7).all(1)&(q[:,0]<[w-7,h-7]).all(1)
    usable=visible&ok.ravel().astype(bool)&ok2.ravel().astype(bool)&(e.ravel()<27)&(np.linalg.norm(rev[:,0]-pts[:,0],axis=1)<1.25)
    vectors=(q[:,0]-pts[:,0]).reshape(len(xy),len(pattern),2)
    usable=usable.reshape(len(xy),len(pattern))
    out=[];weight=[]
    for s in (slice(0,5),slice(5,None)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            flow=np.nanmedian(np.where(usable[:,s,None],vectors[:,s],np.nan),axis=1)
        agree=usable[:,s]&(np.linalg.norm(vectors[:,s]-flow[:,None],axis=2)<2.4)
        out.append(np.nan_to_num(flow));weight.append(agree.sum(1))
    return np.stack(out,1),np.stack(weight,1)


def measure(task):
    ii,pts,shot=task
    data=np.zeros((len(ii),seed.shape[1],2,2),'f4');votes=np.zeros(data.shape[:-1],'u1')
    last=None
    for j,i in enumerate(ii):
        if shot[i]!=shot[i+1]:
            last=None
            continue
        if last is None:last=cv2.cvtColor(reader.read(int(pts[i])),cv2.COLOR_RGB2GRAY)
        nxt=cv2.cvtColor(reader.read(int(pts[i+1])),cv2.COLOR_RGB2GRAY)
        data[j],votes[j]=displacements(last,nxt,seed[i])
        last=nxt
    return data,votes


def run():
    OUT.mkdir(exist_ok=True)
    with np.load(PARENT/'modes.npz') as z:pts=z['pts']
    with np.load(PARENT/'blade_paths.npz') as z:shot=z['shot']
    with np.load(WORK/'visible_programme'/'wholebody133.npz') as z:raw=z['raw']
    uv,world=project_model(PARENT)
    obs=raw[:,np.r_[np.arange(17),91+HAND,112+HAND]]
    seed=np.concatenate([obs[:,:,:2],uv[:,47:]],axis=1)
    src=np.nan_to_num(seed).astype('f4')
    spans=np.array_split(np.arange(len(pts)-1),60)
    with ProcessPoolExecutor(4,initializer=init,initargs=(meta['source']['path'],src)) as pool:
        rows=[]
        for index,result in enumerate(pool.map(measure,((ii,pts,shot) for ii in spans))):
            rows.append(result)
            if index%10==0:print('source pairs',index+1,len(spans),flush=True)
    flow,votes=map(np.concatenate,zip(*rows))
    file=OUT/'source_motion.pending.npz'
    np.savez_compressed(file,pts=pts,shot=shot,seed=seed,observations=obs,uv=uv,world=world,flow=flow,votes=votes,
                        parent_sha256=digest(PARENT/'candidate.npz'))
    file.replace(OUT/'source_motion.npz')


if __name__=='__main__':run()
