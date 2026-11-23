"""Measure original-frame body, hands, heel and toe candidates throughout all nine shots."""
from concurrent.futures import ProcessPoolExecutor
import av
import cv2
import numpy as np
from single_motion_hands import WEIGHT,CACHE,WORK,prepared,meta
from runner_image_review import digest

FOLDER=WORK/'visible_programme'


def worker():
    import onnxruntime as ort
    from rtmlib import RTMPose
    global detector
    ctor=ort.InferenceSession
    opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
    def bounded(*a,**kw):
        kw['sess_options']=opt
        return ctor(*a,**kw)
    cv2.setNumThreads(1);ort.InferenceSession=bounded
    try:detector=RTMPose(str(WEIGHT),model_input_size=(288,384),backend='onnxruntime',device='cpu')
    finally:ort.InferenceSession=ctor


def extract(task):
    pts,boxes=task;dst=FOLDER/f'body_{pts[0]}_{pts[-1]}.npz'
    if dst.exists():return dst
    out=np.full((len(pts),133,3),np.nan,'f4')
    wanted={int(stamp):i for i,stamp in enumerate(pts)}
    with av.open(meta['source']['path']) as media:
        stream=media.streams.video[0];stream.thread_type='FRAME';stream.thread_count=2
        media.seek(int(pts[0]),stream=stream)
        for f in media.decode(stream):
            i=wanted.pop(f.pts,None)
            if i is None:continue
            p,s=detector(f.to_ndarray(format='bgr24'),[boxes[i]])
            out[i]=np.concatenate([p[0],s[0,:,None]],axis=1)
            if not wanted:break
    if wanted:raise ValueError('Missing original exposures')
    tmp=dst.with_suffix('.part.npz')
    np.savez_compressed(tmp,pts=pts,raw=out);tmp.replace(dst)
    return dst


def run():
    FOLDER.mkdir(exist_ok=True)
    with np.load(prepared/'input.npz') as z:pts,boxes,shots=z['pts'],z['source_bbox'].copy(),z['shot_ids']
    ok=np.isfinite(boxes).all(1)&(boxes[:,2:]>boxes[:,:2]).all(1)
    for shot in np.unique(shots):
        ids=shots==shot
        for k in range(4):boxes[ids,k]=np.interp(pts[ids],pts[ids&ok],boxes[ids&ok,k])
    raw=np.full((len(pts),133,3),np.nan,'f4')
    with np.load(CACHE) as z:
        at=np.searchsorted(pts,z['pts']);np.testing.assert_array_equal(pts[at],z['pts'])
        raw[at]=z['raw_wholebody133']
    need=np.flatnonzero(~np.isfinite(raw[:,0,0]))
    spans=np.array_split(need,(len(need)+159)//160)
    with ProcessPoolExecutor(4,initializer=worker) as pool:
        for i,path in enumerate(pool.map(extract,[(pts[idx],boxes[idx]) for idx in spans])):
            with np.load(path) as z:raw[np.searchsorted(pts,z['pts'])]=z['raw']
            if i%6==0:print('source measurements',i+1,len(spans),flush=True)
    if not np.isfinite(raw).all():raise ValueError('Nonfinite source keypoint')
    np.savez_compressed(FOLDER/'wholebody133.npz',pts=pts,raw=raw,source_sha256=meta['source']['sha256'],model=digest(WEIGHT))


if __name__=='__main__':run()
