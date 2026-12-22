"""Read source-clock hand landmarks for the joint body and skate solve."""
import av
import cv2
import numpy as np
from pathlib import Path
from runner_image_review import WORK
from fit_transitions import prepared
from joint_review import meta


FILE = WORK/'source_hand_landmarks.npz'
CACHE = Path('D:/CodexData/RinkSpace_Data/runs/body_s01_20261029/next_round_20261029/wholebody/wholebody_coco23.npz')
WEIGHT = Path('D:/CodexData/RinkSpace_Data/cache/pretrained/rtmw/rtmw_l_384x288.onnx')
HAND = np.array([5,6,7,9,10,11,17,18,19,13,14,15,1,2,3])


def hand_factor(ref, camera_model, observation, wrist_pixels, rolling, basis_ids, basis_weights):
    import torch
    from joint_source_objective import tensor as T, matrix, qexp
    from scipy.spatial.transform import Rotation
    with np.load(FILE) as source:
        np.testing.assert_array_equal(source['pts'],ref.p['pts'])
        raw=source['raw']
    # Compare corresponding wrists before admitting a handed candidate in a crossing.
    wrist_rows=raw[:,:,0,:2]
    nominal=np.linalg.norm(wrist_rows-wrist_pixels,axis=-1)
    other=np.linalg.norm(wrist_rows-wrist_pixels[:,::-1],axis=-1)
    swap=np.isfinite(other).all(1)&(other.sum(1)+12<nominal.sum(1))
    raw[swap]=raw[swap,::-1]
    observed_wrist=T(np.nan_to_num(raw[:,:,0,:2]))
    near=np.linalg.norm(raw[:,:,0,:2]-wrist_pixels,axis=-1)
    span=np.maximum(25, .18*np.linalg.norm(observation[:,5]-observation[:,11],axis=1))
    active=(near<span[:,None])|(np.isnan(near)&(raw[:,:,0,2]>.70))
    raw=raw[:,:,np.r_[HAND,[8,12,20,16,4]]]
    seen=np.isfinite(raw).all(-1)&(raw[:,:,:,2]>.35)&active[:,:,None]
    conf=T(np.where(seen,np.nan_to_num(raw[:,:,:,2])**2,0))
    target=T(np.nan_to_num(raw[:,:,:,:2]))
    local=ref.at(ref.times).get('hand_local_R')
    if local is None:
        local=np.broadcast_to(ref.body.default[3:].reshape(2,15,3,3),(len(ref.times),2,15,3,3))
    base=T(local.reshape(-1,2,5,3,3,3))
    links=np.arange(25,55)
    bones=T(((ref.body.J[links]-ref.body.J[ref.body.parents[links]])*ref.body.scale*ref.binding.ratio).reshape(2,5,3,3))
    delta=torch.nn.Parameter(torch.zeros((len(ref.absolute_curve.position_controls),2,5,3,3),device='cuda'))
    def local_pose(sl):
        dv=(delta[basis_ids[sl]]*basis_weights[sl,:,None,None,None,None]).sum(1)
        return base[sl]@matrix(qexp(dv))
    def loss(sl,j,r,scale):
        local_r=local_pose(sl)
        frame=r[:,20:22,None]
        pos=j[:,20:22,None]
        chain=[]
        for k in range(3):
            pos=pos+(frame@bones[:,:,k,:,None]).squeeze(-1)*scale
            chain.append(pos)
            frame=frame@local_r[:,:,:,k]
        tip=pos+(frame@(.72*bones[:,:,2,:,None])).squeeze(-1)*scale
        world=torch.cat([torch.stack(chain,3).flatten(2,3),tip],2)
        uv=camera_model.proj(world.flatten(1,2)/ref.binding.ratio,sl).reshape(len(pos),2,20,2)+rolling[sl,:,None]
        wrist=camera_model.proj(j[:,20:22]/ref.binding.ratio,sl)+rolling[sl]
        e=uv-target[sl]
        rel=e-(wrist-observed_wrist[sl])[:,:,None]
        cost=32*(.25*(torch.sqrt(1+(e/4).square())-1)+.75*(torch.sqrt(1+(rel/4).square())-1)).sum(-1)
        return (cost*conf[sl]).sum()/conf[sl].sum().clamp_min(1)
    def result():
        with torch.no_grad():
            mat=local_pose(slice(None)).reshape(-1,3,3).cpu().double().numpy()
        return Rotation.from_matrix(mat).as_rotvec().reshape(len(ref.times),2,15,3)
    return delta,loss,result


def read_source():
    import onnxruntime as ort
    from rtmlib import RTMPose
    cv2.setNumThreads(1)
    session = ort.InferenceSession
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    def bounded(*args, **kw):
        kw['sess_options'] = options
        return session(*args, **kw)
    ort.InferenceSession = bounded
    try:
        detector = RTMPose(str(WEIGHT),model_input_size=(288,384),backend='onnxruntime',device='cpu')
    finally:
        ort.InferenceSession = session
    with np.load(prepared/'input.npz') as z:
        pts, boxes, shots = z['pts'], z['source_bbox'].copy(), z['shot_ids']
    raw = np.full((len(pts),2,21,3), np.nan, dtype='f4')
    with np.load(CACHE) as z:
        idx = np.searchsorted(pts,z['pts'])
        np.testing.assert_array_equal(pts[idx],z['pts'])
        raw[idx] = z['raw_wholebody133'][:,91:].reshape(-1,2,21,3)
    valid = np.isfinite(boxes).all(1)&(boxes[:,2:]>boxes[:,:2]).all(1)
    for shot in np.unique(shots):
        take = shots==shot
        for k in range(4):
            boxes[take,k] = np.interp(pts[take],pts[take&valid],boxes[take&valid,k])
    select = np.arange(len(pts))%3==0
    select[np.flatnonzero(shots[1:]!=shots[:-1])] = True
    select[np.flatnonzero(shots[1:]!=shots[:-1])+1] = True
    select[-1] = True
    need = {int(pts[i]):i for i in np.flatnonzero(select&~np.isfinite(raw[:,0,0,0]))}
    with av.open(meta['source']['path']) as stream:
        video = stream.streams.video[0]
        stream.seek(min(need),stream=video)
        count=0
        for frame in stream.decode(video):
            i = need.pop(frame.pts,None)
            if i is None:
                continue
            xy,score = detector(frame.to_ndarray(format='bgr24'),[boxes[i]])
            raw[i] = np.concatenate([xy[0],score[0,:,None]],axis=1)[91:].reshape(2,21,3)
            count+=1
            if count%400==0:
                print('hand exposures',count,'remaining',len(need),flush=True)
            if not need:
                break
    if need:
        raise ValueError('Missing selected source timestamps')
    np.savez_compressed(FILE,pts=pts,raw=raw,model=str(WEIGHT),source_sha256=meta['source']['sha256'])


if __name__=='__main__':
    read_source()
