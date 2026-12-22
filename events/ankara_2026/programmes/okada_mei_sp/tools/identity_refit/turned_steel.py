"""Find repeated views of the same exposed steel on the original footage."""
import cv2
import numpy as np
from joint_review import SourceVideo, meta
from rail_source_fit import OUT, PARENT, log
from runner_image_review import digest


# Original pixels on the rear and forward sections of the same running edge.
# Each rectangle includes the posts and the adjacent leather as an appearance
# check. Read a new pose only when its local image structure matches as well.
EXAMPLES=[
    (157.10,1,(661,623,720,677),((688,668),(670,635))),
    (157.74,1,(1190,625,1238,674),((1218,667),(1232,643))),
    (156.46,1,(1407,620,1469,717),((1428,709),(1461,625))),
    (157.98,1,(555,625,616,680),((590,669),(564,634))),
    (156.70,1,(778,626,830,690),((803,685),(790,637))),
]

# The low-threshold search also matches board stripes and white leather. These
# additional native exposures show the same two steel stations on inspection.
CONFIRMED=[(156.44,1),(156.68,1),(157.12,1),(157.54,1)]


def register(pts,target,weight,parentsha):
    accepted=np.zeros_like(weight)
    for sec,f in [(v[0],v[1]) for v in EXAMPLES]+CONFIRMED:
        i=int(np.argmin(abs(pts/12800-sec)))
        if weight[i,f]<=0:raise ValueError(('Missing original match',sec,f))
        accepted[i,f]=weight[i,f]
    np.savez_compressed(OUT/'turned_steel.npz',pts=pts,weight=accepted,target=target,
                        candidate_weight=weight,parent=parentsha)
    log('turned_steel_saved',candidates=(weight>0).sum(0).tolist(),accepted=(accepted>0).sum(0).tolist())


def feature(gray):
    # Local brightness and signed gradients retain the dark supports on one
    # side of the steel. The bright ice may vary with camera exposure.
    g=gray.astype('f4')
    x=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3)*.25
    y=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)*.25
    return np.stack([g-cv2.GaussianBlur(g,(0,0),3.0),x,y],axis=-1)


def measure():
    cv2.setNumThreads(1)
    with np.load(OUT/'raw_profiles.npz') as z:
        line=z['line'];pts=z['pts'];ankle=z['ankle'];parentsha=str(z['parent'])
    assert parentsha==digest(PARENT/'candidate.npz')
    # The local projected camera scale is shared across feet in an exposure.
    from query_single_motion import ProgrammeMotion
    m=ProgrammeMotion(PARENT);ids=np.arange(len(pts))
    with np.load(PARENT/'result.npz') as z:root=z['native22_world_mid'][:,:1]
    jac=np.concatenate([m.camera.with_jacobian(root[k]/m.ref.binding.ratio,k)[1] for k in np.array_split(ids,65)])
    px=np.sqrt((jac[:,0]**2).sum((1,2))/2)
    reader=SourceVideo(meta['source']['path'],(1,12800))
    bank=[];direct={}
    for sec,f,(x,y,r,b),ends in EXAMPLES:
        i=int(abs(pts/12800-sec).argmin())
        raw=cv2.cvtColor(reader.read(int(pts[i])),cv2.COLOR_RGB2GRAY)
        bank.append((raw[y:b,x:r],np.array(ends)-[x,y],px[i]))
        direct[i,f]=ends
    target=np.zeros((len(pts),2,2,2));weight=np.zeros((len(pts),2))
    cv_cache={}
    for i,stamp in enumerate(pts):
        raw=cv2.cvtColor(reader.read(int(stamp)),cv2.COLOR_RGB2GRAY)
        for f in range(2):
            centre=line[i,f].mean(0)
            for j,(patch,ends,scale) in enumerate(bank):
                ratio=px[i]/scale
                if not .55<ratio<1.7:continue
                size=round(ratio*10)/10
                if (j,size) not in cv_cache:
                    tmp=cv2.resize(patch,None,fx=size,fy=size)
                    cv_cache[j,size]=feature(tmp)
                template=cv_cache[j,size];h,w=template.shape[:2]
                if np.linalg.norm(centre-ankle[i,f])>3.2*max(h,w):continue
                xy=np.rint(centre-ends.mean(0)*size).astype(int)
                rad=int(np.clip(40*ratio,25,55))
                x,y=np.maximum(xy-rad,0);r,b=np.minimum(xy+[w+rad,h+rad],[1920,1080])
                if r-x<w or b-y<h:continue
                # Reject pairs whose actual registered steel is closer to the
                # other skate. Board edges alone do not explain both posts.
                region=feature(raw[y:b,x:r]);score=cv2.matchTemplate(region,template,cv2.TM_CCORR_NORMED)
                _,val,_,loc=cv2.minMaxLoc(score)
                if val<.47 or val<=weight[i,f]:continue
                pos=np.array([x,y])+loc+ends*size
                if np.linalg.norm(pos.mean(0)-centre)>np.linalg.norm(pos.mean(0)-line[i,1-f].mean(0))-7:continue
                target[i,f]=pos;weight[i,f]=val
        if i%1600==0:log('turned_source',frame=i)
    for (i,f),ends in direct.items():target[i,f]=ends;weight[i,f]=1.
    reader.close()
    register(pts,target,weight,parentsha)


if __name__=='__main__':measure()
