"""Inspect both feet at every original exposure without a projected search template."""
from pathlib import Path
import json
import cv2
import numpy as np
import av
from joint_evidence import OBS, WORK, PROJECT, PROGRAM, digest, write

ROOT = WORK / 'runner_redo'
DIR = Path(__file__).parent
OLD = WORK / 'named_delivery'
LABELS = ['直接双带候选', '多条材料线竞争', '只有单条边，钢刃身份待核',
          '两鞋重叠，钢刃归属待核', '截出画面', '脚部源定位不足', '搜索区内无足够双带剖面']
def read_json(p):
    return json.loads(Path(p).read_text('utf8'))

def source_windows(pts, shots):
    # Determine the test times from shot clocks before inspecting new material.
    old = read_json(WORK/'protocol.json')['test_s'] + read_json(WORK/'named_method.json')['windows']
    sec = pts/12800
    forbidden = np.zeros(len(sec), bool)
    for a,b in old:
        forbidden |= (sec>=a-.50)&(sec<=b+.50)
    rows=[]
    for shot in np.unique(shots):
        ids=np.flatnonzero(shots==shot)
        # A short shot can already be fully covered by earlier tests. Keep it
        # in the original blind test and do not reuse frames as a new reserve.
        choices=ids[16:-16]
        choices=[i for i in choices if not forbidden[i-16:i+17].any()]
        if choices:
            target=np.quantile(ids,.61)
            i=min(choices,key=lambda i:abs(i-target))
            rows.append([float(sec[i-10]),float(sec[i+10])])
    return rows

def measure(gray, anchors, ankle, knee, span, overlap, is_visible, det):
    imh,imw=gray.shape
    points=anchors[np.isfinite(anchors).all(1)]
    is_polygon=len(points)>=6 and is_visible
    if is_polygon:
        lo,hi=np.percentile(points,[1,99],axis=0); center=(hi+lo)*.5
        size=max(10.,min(190.,np.max(hi-lo)));pad=max(9.,size*.42)
        roi=np.r_[lo-pad,hi+pad]
    elif np.isfinite(ankle).all():
        direction=ankle-knee
        if not np.isfinite(direction).all():direction=np.array([0.,1.])
        direction=direction/max(1,np.linalg.norm(direction))
        size=np.clip(span*.13,12,150);center=ankle+direction*size*.42
        roi=np.r_[center-size*1.05,center+size*1.05]
    else:
        return 5, [], 0.
    x,y,r,b=np.rint(roi).astype(int)
    x,y,r,b=max(0,x),max(0,y),min(imw,r),min(imh,b)
    if r-x<8 or b-y<8:return 4,[],0.
    cut=np.ascontiguousarray(gray[y:b,x:r])
    lines=det.detect(cut)[0]
    sharp=float(cv2.Laplacian(cut,cv2.CV_32F).var())
    if lines is None:return (3 if overlap>.2 else 6),[],sharp
    seg=lines[:,0].reshape(-1,2,2)+[x,y]
    vec=seg[:,1]-seg[:,0];length=np.linalg.norm(vec,axis=1)
    good=(length>=max(5,.13*size))&(length<1.8*size)
    seg,vec,length=seg[good],vec[good],length[good]
    if not len(seg):return (3 if overlap>.2 else 6),[],sharp
    mid=seg.mean(1);u=vec/length[:,None]
    # Signed brightness profile: a blade has a resolved dark band and nearby
    # mounting/sole evidence. Keep its two edges distinct from a single shadow.
    normal=np.column_stack((-u[:,1],u[:,0]));ts=np.linspace(-.39,.39,7)
    offsets=np.arange(-3,4)
    grid=mid[:,None,None]+vec[:,None,None]*ts[None,:,None,None]+normal[:,None,None]*offsets[None,None,:,None]
    coord=np.rint(grid).astype(int)
    vals=gray[np.clip(coord[...,1],0,imh-1),np.clip(coord[...,0],0,imw-1)].astype(float).mean(1)
    edge=np.abs(vals[:,1:3].mean(1)-vals[:,4:6].mean(1))
    dist=np.linalg.norm(mid-center,axis=1)
    separation=(mid[:,None]-mid[None,:])
    nd=np.abs((separation*normal[:,None]).sum(2))
    tangent=np.abs((separation*u[:,None]).sum(2))
    parallel=np.abs(u@u.T)
    neighbors=(parallel>.86)&(nd>=max(1.7,size*.035))&(nd<=max(5,size*.29))&(tangent<.45*(length[:,None]+length[None,:]))
    line_support=(neighbors*np.minimum(edge[None,:],45)*np.minimum(1,length[None,:]/np.maximum(8,length[:,None]))).max(1)
    # Interior sole/shoe location guides the footward half-plane for all orientations.
    origin=ankle if np.isfinite(ankle).all() else center
    outward=mid-origin;other_inward=((mid[None,:]-mid[:,None])*outward[:,None]).sum(-1)<0
    partners=(neighbors&other_inward).any(1)
    score=(edge.clip(0,45)*.48+line_support*.48+np.minimum(length/size,.85)*18) * np.exp(-.7*(dist/size)**2)
    if is_polygon:
        # Evaluate both inside and outside the old outline, never clip edges to it.
        d=np.array([abs(cv2.pointPolygonTest(points.astype('f4'),tuple(map(float,pt)),True)) for pt in mid])
        score*=np.exp(-.65*(d/max(4,.27*size))**2)
    # Prefer the ice-facing edge only when a second, inboard material line is visible.
    score*=np.where(partners,1.,.54)
    order=np.argsort(-score);keep=[]
    for idx in order:
        if score[idx]<3:break
        if any(parallel[idx,j]>.93 and nd[idx,j]<2.5 and tangent[idx,j]<.4*(length[idx]+length[j]) for j in keep):continue
        keep.append(idx)
        if len(keep)==3:break
    rows=[(seg[j],score[j],edge[j],line_support[j],bool(partners[j])) for j in keep]
    if overlap>.2:why=3
    elif not rows:why=6
    elif not rows[0][4] or rows[0][2]<5 or rows[0][3]<4:why=2
    elif len(rows)>1 and rows[1][1]>.83*rows[0][1] and rows[1][4]:why=1
    else:why=0
    return why,rows,sharp

def run():
    ROOT.mkdir(exist_ok=True)
    cv2.setNumThreads(1);det=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    with np.load(OBS/'body_track_source.npz') as z:
        order=z['model_joint_ids'].argsort(1);body=np.take_along_axis(np.where(z['use'][...,None],z['uv'],np.nan),order[:,:,None],axis=1);pts=z['pts']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        np.testing.assert_array_equal(pts,z['source_pts']);poly=z['region'];valid=z['boundary_valid'];visible=z['visible']&(z['role']==1)
        shots=z['shot_ids'];overlap=z['source_pair_overlap'];identity=str(z['source_video_sha256'])
    with np.load(WORK/'named_delivery_whole.npz') as z:sw=z['source_leg_identity'][:,1]>.5
    # Source-only side correction, archived separately from final model associations.
    for k in (13,15):body[sw,k:k+2]=body[sw,k:k+2][:,::-1]
    source=read_json(OLD/'source.json')['source_episode_review']['source_video']['path']
    sha=digest(source);assert sha==identity
    cfg=dict(source=source,source_sha256=sha,pts=[int(pts[0]),int(pts[-1])],algorithm=digest(__file__),
        additional_test=source_windows(pts,shots),guard_s=.1,labels=LABELS,
        test_semantics='Exclude new pixel-line factors in the complete windows and guards before inspecting results. Historical full image/body initialization remains. Original all-factor blind experiment is a separate model.')
    write(ROOT/'image_method.json',cfg)
    n=len(pts);segments=np.full((n,2,3,2,2),np.nan,'f4');scores=np.zeros((n,2,3,4),'f4')
    reason=np.zeros((n,2),'u1');sharp=np.zeros((n,2),'f4')
    with av.open(source) as vid:
        vs=vid.streams.video[0];vid.seek(int(pts[0]),stream=vs);i=0
        for im in vid.decode(vs):
            if im.pts<pts[0]:continue
            if i==n:break
            assert im.pts==pts[i] and im.time_base.numerator==1 and im.time_base.denominator==12800
            gray=im.to_ndarray(format='gray')
            y=body[i,:,1];y=y[np.isfinite(y)];span=np.ptp(y) if len(y)>=2 else 220.
            for f in range(2):
                why,rows,sharp[i,f]=measure(gray,np.where(valid[i,f,:,None],poly[i,f],np.nan),body[i,15+f],body[i,13+f],span,overlap[i],visible[i,f],det)
                reason[i,f]=why
                for j,(seg,score,edge,pair,inside) in enumerate(rows):
                    segments[i,f,j]=seg;scores[i,f,j]=[score,edge,pair,inside]
            i+=1
            if i%1000==0:print('source exposures',i,flush=True)
    assert i==n
    np.savez_compressed(ROOT/'raw_lines.npz',pts=pts,segments=segments,scores=scores,reason=reason,sharp=sharp,overlap=overlap)
    print('source complete',np.bincount(reason.ravel(),minlength=len(LABELS)),flush=True)
if __name__=='__main__':run()
