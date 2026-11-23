"""Read both foreshortened runners in native footage and refit the articulated skates."""
import argparse
import json
import shutil
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy import sparse
from scipy.interpolate import BSpline, CubicSpline
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from joint_review import SourceVideo, meta
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK, digest, write


PARENT = WORK / 'visible_rail'
OUT = WORK / 'axial_blades'


def log(event, **values):
    row = dict(event=event, time=time.time(), **values)
    print(row, flush=True)
    with (OUT/'fit.jsonl').open('a', encoding='utf8') as stream:
        stream.write(json.dumps(row) + '\n')


def prepare():
    OUT.mkdir(exist_ok=True)
    log('geometry', parent=digest(PARENT/'candidate.npz'))
    m = ProgrammeMotion(PARENT)
    with np.load(PARENT/'rail_review_series.npz') as before:
        uv = before['current_line']
        pts = before['pts']
        assert str(before['model']) == digest(PARENT/'candidate.npz')
    with np.load(PARENT/'raw_profiles.npz') as before:
        local = before['local']
    with np.load(PARENT/'result.npz') as old:
        rotation = old['skate_R_world_mid']
        origin = old['skate_origin_world_mid']
    with np.load(PARENT/'blade_paths.npz') as before:
        support = before['support']
        shot = before['shot']
    w = origin[:,:,None] + np.einsum('nfij,fkj->nfki',rotation,local)
    jac = []
    for ii in np.array_split(np.arange(len(pts)), 80):
        _, j, *_ = m.camera.with_jacobian(w[ii].reshape(len(ii),-1,3)/m.ref.binding.ratio, ii)
        jac.append(j.reshape(len(ii),2,-1,2,3)/m.ref.binding.ratio)
    jac = np.concatenate(jac)
    delta = w[:,:,-1]-w[:,:,0]
    pitch = np.degrees(np.arctan2(delta[:,:,2],np.linalg.norm(delta[:,:,:2],axis=-1)))
    axis = np.cross(delta, [0.,0.,1.])
    axis /= np.maximum(1e-10,np.linalg.norm(axis,axis=2,keepdims=True))
    scale = np.linalg.svd(jac[:,:,12],compute_uv=False).mean(-1)
    # Length of the horizontal heading in the image. A lifted tail itself
    # must not make a depth-facing skate look like a well-observed side view.
    flat = np.cross([0.,0.,1.],axis)
    aspect = np.linalg.norm(np.einsum('nfij,nfj->nfi',jac[:,:,12],flat),axis=-1)/scale
    np.savez_compressed(OUT/'geometry.npz',pts=pts,uv=uv,jac=jac,world=w,rotation=rotation,
                        origin=origin,axis=axis,pitch=pitch,aspect=aspect,scale=scale,support=support,shot=shot)
    log('survey', foot_exposures=aspect.size, foreshortened=(aspect<.72).sum(0).tolist())


# Endpoints on the straight, visible material, in tail-to-front order. The
# toe pick bends away from this segment. Keep the reported exposure and two
# neighbours out of the fit so their bearings can be measured on replay.
GLIDE = [
    (52.16,(1072,853),(1005,843)), (52.32,(1108,847),(1047,836)),
    (52.48,(1149,846),(1099,834)), (52.56,(1175,845),(1133,835)),
    (52.70,(1232,849),(1185,838)), (52.84,(1287,859),(1240,850)),
    (53.00,(1320,877),(1269,866)), (53.16,(1346,891),(1293,879)),
    (53.32,(1369,890),(1316,882)),
]
HELD = {52.32,52.56,53.0}
SURVEY_READINGS = [
    (26.36, 0, (945, 1039), (963, 1038)),
    (30.06, 0, (829, 805), (878, 823)),
    (32.42, 1, (1036, 794), (1093, 795)),
    (36.78, 0, (710, 817), (728, 806)),
    (41.7, 0, (864, 892), (886, 892)),
    (45.08, 1, (774, 929), (809, 919)),
    (47.64, 0, (1028, 939), (1075, 950)),
    (50.12, 1, (982, 858), (1010, 850)),
    (51.9, 0, (648, 838), (680, 857)),
    (56.46, 1, (722, 878), (795, 883)),
    (57.32, 1, (639, 864), (734, 833)),
    (60.5, 0, (905, 756), (926, 752)),
    (61.64, 0, (898, 744), (951, 755)),
    (65.7, 0, (1104, 884), (1167, 879)),
    (68.18, 0, (977, 832), (996, 824)),
    (68.28, 1, (1002, 825), (1044, 835)),
    (75.74, 1, (883, 829), (900, 833)),
    (78.18, 1, (836, 933), (869, 924)),
    (79.38, 1, (1000, 856), (1043, 836)),
    (82.64, 1, (821, 838), (863, 837)),
    (91.84, 1, (1064, 916), (1071, 918)),
    (98.88, 0, (744, 922), (812, 919)),
    (99.98, 0, (608, 915), (663, 905)),
    (101.98, 1, (1080, 956), (1127, 965)),
    (103.24, 0, (582, 911), (645, 925)),
    (104.9, 0, (672, 908), (684, 893)),
    (109.08, 1, (825, 877), (878, 883)),
    (112.16, 1, (587, 1005), (660, 984)),
    (113.84, 1, (547, 1064), (599, 1085)),
    (115.8, 1, (829, 831), (863, 819)),
    (117.8, 1, (1024, 812), (1040, 809)),
    (122.6, 0, (1033, 963), (1112, 966)),
    (122.84, 1, (1142, 965), (1180, 965)),
    (125.68, 1, (725, 945), (780, 932)),
    (131.5, 0, (967, 811), (982, 809)),
    (137.54, 0, (867, 940), (897, 950)),
    (138.78, 1, (946, 911), (979, 914)),
    (141.98, 1, (737, 841), (765, 835)),
    (145.12, 1, (642, 760), (674, 765)),
    (152.32, 0, (927, 960), (984, 960)),
    (156.92, 0, (1015, 889), (1061, 885)),
    (168.46, 1, (1150, 992), (1182, 975)),
    (169.62, 1, (1151, 1049), (1212, 1037)),
    (172.12, 0, (1123, 993), (1160, 979)),
    (173.24, 0, (980, 951), (1001, 950)),
    (175.42, 0, (879, 959), (933, 967)),
    (185.64, 1, (804, 974), (854, 977))
]
STATIONS = np.array([1,21])
# Source terminal readings. One indicates a toe facing the camera, zero a
# heel. No position is assigned to the hidden endpoint in the original.
TERMINALS = [
    (25.78, 1, 1041, 961, 1),
    (26.36, 0, 954, 1042, 0),
    (27.88, 1, 1040, 846, 1),
    (34.54, 1, 779, 892, 0),
    (43.14, 1, 1060, 878, 1),
    (74.96, 1, 927, 809, 1),
    (86.62, 1, 965, 846, 1),
    (91.84, 1, 1068, 917, 1),
    (95.66, 0, 930, 859, 0),
    (116.8, 0, 861, 800, 1),
    (135.08, 0, 1165, 830, 0),
    (144.8, 0, 670, 744, 1),
    (171.16, 1, 884, 926, 0),
    (184.56, 1, 879, 937, 1),
    (186.68, 0, 846, 1018, 1),
    (188.34, 1, 957, 883, 1)
]
ANGLES = np.arange(-48,49,4.)
OFFSETS = np.arange(-22,23,2.)

# Read on the unpainted original after the fit. A single point specifies
# the nearest visible terminal; it says nothing about the hidden endpoint.
CHECK_PIXELS = [
    (52.30,0,[(1042,836),(1102,848)]), (52.40,0,[(1072,834),(1127,846)]),
    (52.62,0,[(1154,835),(1196,846)]), (52.78,0,[(1218,842),(1263,853)]),
    (53.06,0,[(1271,872),(1329,884)]), (61.68,0,[(904,747),(943,757)]),
    (82.60,1,[(814,834),(871,839)]), (112.12,1,[(592,1009),(656,988)]),
    (32.46,1,[(1031,799),(1081,802)]), (25.84,1,[(1101,966)]),
    (95.70,0,[(971,861)]), (135.12,0,[(1160,832)]),
]


def image_hypotheses(g,i,f):
    world=g['world'][i,f]; rel=world-world[12]
    rot=Rotation.from_rotvec(np.radians(ANGLES-g['pitch'][i,f])[:,None]*g['axis'][i,f]).as_matrix()
    shift=np.einsum('aij,kj->aki',rot,rel)-rel
    uv=g['uv'][i,f]+np.einsum('kij,akj->aki',g['jac'][i,f],shift)
    direction=uv[:,21]-uv[:,1]
    normal=direction[:,::-1]*[-1,1]/np.linalg.norm(direction,axis=-1,keepdims=True).clip(1)
    normal*=np.where(normal[:,1:]<0,-1,1)
    return uv,normal


def read_scores(gray,g,i,f):
    uv,normal=image_hypotheses(g,i,f)
    stations=[2,4,7,10,13,16,19,21]
    xy=uv[:,None,stations]+OFFSETS[None,:,None,None]*normal[:,None,None]
    # Measure the steel ridge against pixels on each side. A lone high
    # contrast sole edge or a painted rink line extending well beyond the
    # boot supplies little evidence for this finite piece of material.
    radius=np.clip(g['scale'][i,f]*.009,1.6,5.)
    span=uv[:,21]-uv[:,1]
    extension=np.stack([uv[:,1]-.28*span,uv[:,21]+.28*span],axis=1)
    xy=np.concatenate([xy,extension[:,None]+OFFSETS[None,:,None,None]*normal[:,None,None]],axis=2)
    samples=[]
    for d in [-2.,-1.,0.,1.,2.]:
        pix=xy+normal[:,None,None]*d*radius
        px,py=np.moveaxis(pix.reshape(-1,xy.shape[2],2).astype('f4'),-1,0)
        samples.append(cv2.remap(gray,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(xy.shape[:-1]).astype(float))
    a,b,c,d,e=samples
    dark=np.minimum((a+b)*.5-c,(d+e)*.5-c)
    light=np.minimum(c-(a+b)*.5,c-(d+e)*.5)
    # The metal changes polarity during one glide. All sampled stations
    # vote for the same polarity, preserving the line's full extent.
    def strength(v):
        inside=np.sort(np.clip(v[:,:,:8],-12,48),axis=2)
        return .65*inside[:,:,1:6].mean(2)+.35*inside[:,:,6:].mean(2)-.25*v[:,:,8:].clip(0,48).mean(2)
    score=np.maximum(strength(dark),strength(light))
    return score, np.linalg.norm(span,axis=1)


def read():
    with np.load(OUT/'geometry.npz') as z:g=dict(z)
    n=len(g['pts']);cv2.setNumThreads(1)
    reader=SourceVideo(meta['source']['path'],(1,12800))
    evidence=np.zeros((n,2,len(ANGLES),len(OFFSETS)),'f4')
    seen=np.zeros((n,2),bool)
    for i,stamp in enumerate(g['pts']):
        raw=reader.read(int(stamp))
        gray=cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY)
        for f in (0,1):
            if g['aspect'][i,f]>.86:continue
            center=g['uv'][i,f,12]
            if np.any(center<[7,7]) or np.any(center>[1913,1073]):continue
            score,length=read_scores(gray,g,i,f)
            # A near-point projection supplies no reliable bearing. A
            # neighbouring exposure can still carry the turn through it.
            score*=np.clip((length[:,None]-5)/12.,0,1)
            evidence[i,f]=score;seen[i,f]=True
        if i%1500==0:log('pixels',exposure=i)
    reader.close()
    np.savez_compressed(OUT/'source_scores.npz',pts=g['pts'],seen=seen,score=evidence,
                        parent=digest(PARENT/'candidate.npz'))
    log('pixels_saved',left_right=seen.sum(0).tolist())


def appearance(gray,xy,scale,shape,tip):
    factor=scale/400.
    warp=np.array([[factor,0,xy[0]-tip[0]*factor],[0,factor,xy[1]-tip[1]*factor]],'f4')
    patch=cv2.warpAffine(gray,warp,shape,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE).astype('f4')
    return patch-cv2.GaussianBlur(patch,(0,0),4.)


def terminals():
    cv2.setNumThreads(1)
    with np.load(OUT/'geometry.npz') as z:g={k:z[k] for k in ('pts','scale','aspect','uv','support','shot')}
    pts=g['pts'];reader=SourceVideo(meta['source']['path'],(1,12800))
    patches=[];direct={}
    for sec,f,x,y,front in TERMINALS:
        i=abs(pts/12800-sec).argmin()
        raw=cv2.cvtColor(reader.read(int(pts[i])),cv2.COLOR_RGB2GRAY)
        patch=appearance(raw,[x,y],g['scale'][i,f],(49,76),(24,66))
        patches.append((patch,front,g['scale'][i,f]))
        direct[i,f]=(x,y,front)
    evidence=np.zeros((len(pts),2));xy=np.zeros((len(pts),2,2));front=np.zeros((len(pts),2),bool)
    for i,stamp in enumerate(pts):
        raw=cv2.cvtColor(reader.read(int(stamp)),cv2.COLOR_RGB2GRAY)
        for f in (0,1):
            if not g['support'][i,f] or g['aspect'][i,f]>.78:continue
            center=g['uv'][i,f,12];scale=g['scale'][i,f]
            if not np.all((center>[7,7])&(center<[1913,1073])):continue
            crop=appearance(raw,center,scale,(117,148),(58,101))
            for patch,style,reference_scale in patches:
                if not .6<scale/reference_scale<1.55:continue
                scores=cv2.matchTemplate(crop,patch,cv2.TM_CCOEFF_NORMED)
                _,peak,_,(x,y)=cv2.minMaxLoc(scores)
                if peak<.68 or peak<=evidence[i,f]:continue
                at=center+(np.array([x+24,y+66])-[58,101])*scale/400.
                if np.linalg.norm(at-center)>.15*scale:continue
                if np.linalg.norm(at-g['uv'][i,1-f,12])<np.linalg.norm(at-center)+.035*scale:continue
                evidence[i,f]=peak;xy[i,f]=at;front[i,f]=style
        if i%2200==0:log('terminal_scan',frame=i)
    reader.close()
    # An isolated local appearance match is weak. Direct native readings
    # remain valid even if the other boot crosses the search region.
    for f in (0,1):
        for k in np.unique(g['shot']):
            ix=np.flatnonzero(g['shot']==k)
            count=gaussian_filter1d((evidence[ix,f]>0).astype(float),2.0)
            evidence[ix[count<.36],f]=0
    for (i,f),(x,y,style) in direct.items():
        evidence[i,f]=1.;xy[i,f]=[x,y];front[i,f]=style
    np.savez_compressed(OUT/'terminal_readings.npz',pts=pts,weight=evidence,xy=xy,front=front)
    log('terminal_saved',readings=(evidence>0).sum(0).tolist())


def terminal_goals(g,target,weight,kind):
    with np.load(OUT/'terminal_readings.npz') as z:
        evidence=z['weight'];pixel=z['xy'];front=z['front']
    with np.load(PARENT/'shoe_warp.npz') as z:warp=z['matrix'];quality=z['quality']
    t=g['pts']/12800.
    # Track verified exposed tips while lace contrast changes.
    for sec,f,x,y,tip in TERMINALS:
        i=abs(t-sec).argmin()
        for direction in (-1,1):
            uv=np.array([x,y],float)
            for step in range(1,19):
                j=i+direction*step
                if j<0 or j>=len(t) or g['shot'][j]!=g['shot'][i] or not g['support'][j,f]:break
                if g['aspect'][j,f]>.72:break
                k=min(j,j-direction)
                if quality[k,f]<.2:break
                mat=warp[k,f] if direction>0 else cv2.invertAffineTransform(warp[k,f])
                uv=mat[:,:2]@uv+mat[:,2]
                strength=.98-.015*step
                if strength>evidence[j,f]:pixel[j,f]=uv;front[j,f]=tip;evidence[j,f]=strength
    for i,f in np.argwhere(evidence>0):
        if weight[i,f]>=2:continue
        j=g['jac'][i,f,12];r=np.cross(j[0],j[1])
        if r[2]<0:r=-r
        r[2]=0.;r/=np.linalg.norm(r).clip(1.e-10)
        # The nearest toe/heel fixes the sign of the depth-facing heading.
        if not front[i,f]:r=-r
        v=g['world'][i,f,-1]-g['world'][i,f,0]
        yaw=np.arctan2(v[0]*r[1]-v[1]*r[0],v[:2]@r[:2])
        if abs(yaw)>np.radians(63) and evidence[i,f]<.995:continue
        # A frontal boot permits small changes of yaw. Only remove the
        # excess outside that cone. Pitch is inferred from neighbouring
        # glide exposures where the horizontal length is well resolved.
        yaw-=np.clip(yaw,-.12,.12)
        ix=np.arange(max(0,i-25),min(len(t),i+26))
        prior=g['pitch'][ix,f]
        use=(g['shot'][ix]==g['shot'][i])&g['support'][ix,f]&(g['aspect'][ix,f]>.48)&(abs(prior+2)<12)
        typical=np.median(prior[use]) if np.any(use) else -2.
        pitch=np.clip(g['pitch'][i,f],typical-6,typical+6)
        rot=orient(g['axis'][i:i+1,f],np.array([[np.radians(pitch-g['pitch'][i,f]),yaw]]))[0]
        rel=g['world'][i,f]-g['world'][i,f,12]
        uv=g['uv'][i,f]+np.einsum('kij,kj->ki',g['jac'][i,f],rel@rot.T-rel)
        end=24 if front[i,f] else 0
        target[i,f]=uv[STATIONS]+pixel[i,f]-uv[end]
        weight[i,f]=18. if evidence[i,f]>.995 else 1.+3.*evidence[i,f]**3
        kind[i,f]=4


def source_strength(gray,curve,scale):
    # Use the unpainted image at the *proposed* orientation. A warp which
    # remains numerically well conditioned can still drift off a moving post.
    tangent=np.gradient(curve,axis=0)
    normal=tangent[:,::-1]*[-1.,1.]/np.linalg.norm(tangent,axis=1,keepdims=True).clip(.01)
    radius=np.clip(.008*scale,1.5,4.)
    xy=curve[:,None]+normal[:,None]*radius*np.arange(-3,4)[None,:,None]
    u,v=np.moveaxis(xy.astype('f4'),-1,0)
    s=cv2.remap(gray,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(float)
    ridge=[]
    for k in (2,3,4):
        dark=np.minimum(s[:,k-2]-s[:,k],s[:,k+2]-s[:,k])
        bright=np.minimum(s[:,k]-s[:,k-2],s[:,k]-s[:,k+2])
        edge=abs(s[:,k-1]-s[:,k+1])
        ridge.append(np.maximum(dark,bright).clip(0,50)+.35*edge.clip(0,50))
    response=np.max(ridge,axis=0)
    return float(.66*np.median(response)+.34*np.percentile(response,25))


def compare_pixels():
    with np.load(OUT/'geometry.npz') as z:pts=z['pts'];before=z['uv'];scale=z['scale']
    with np.load(OUT/'axial_reprojection.npz') as z:
        after=z['uv'];key=str(z['model'])
        assert key==digest(OUT/'candidate.npz')
    reader=SourceVideo(meta['source']['path'],(1,12800));cv2.setNumThreads(1)
    comparison=np.zeros((len(pts),2,2))
    for i,stamp in enumerate(pts):
        im=cv2.cvtColor(reader.read(int(stamp)),cv2.COLOR_RGB2GRAY)
        for f in (0,1):
            for k,curve in enumerate([before[i,f],after[i,f]]):
                if np.all(curve>=[2,2]) and np.all(curve<[1918,1078]):
                    comparison[i,f,k]=source_strength(im,curve[1:23:2],scale[i,f])
    reader.close()
    np.savez_compressed(OUT/'direction_evidence.npz',pts=pts,score=comparison,reference=key,
                        before=digest(PARENT/'candidate.npz'))
    log('compared_original',sha256=key)


def observed_lines(g):
    with np.load(OUT/'source_scores.npz') as z:
        score=z['score'];seen=z['seen']
        assert str(z['parent']) == digest(PARENT/'candidate.npz')
    with np.load(PARENT/'shoe_warp.npz') as z:
        warp=z['matrix'];quality=z['quality']
        np.testing.assert_array_equal(g['pts'],z['pts'])
    with np.load(WORK/'source_steel.npz') as z:
        other=z['uv']
        np.testing.assert_array_equal(g['pts'],z['pts'])
    n=len(score);target=np.zeros((n,2,2,2));weight=np.zeros((n,2));kind=np.zeros((n,2),'u1')
    for f in (0,1):
        pitch=g['pitch'][:,f]
        stance=g['support'][:,f]
        # Compare the whole angle-offset surface. A good score on the
        # present bearing (at any offset) argues against changing its pitch.
        ranked=score[:,f]-.085*abs(OFFSETS)[None,None,:]
        best_offset=np.argmax(ranked,axis=2)
        evidence=ranked.max(2)
        for shot in np.unique(g['shot']):
            ix=np.flatnonzero(g['shot']==shot)
            filtered=gaussian_filter1d(evidence[ix],1.25,axis=0)
            ranked_angle=filtered-.042*abs(ANGLES-pitch[ix,None])
            ranked_angle-=stance[ix,None]*.12*np.maximum(abs(ANGLES+2)-8,0)
            ai=np.argmax(ranked_angle,axis=1)
            old=np.abs(ANGLES-pitch[ix,None]).argmin(1)
            gain=filtered[np.arange(len(ix)),ai]-filtered[np.arange(len(ix)),old]
            for k,i in enumerate(ix):
                if not seen[i,f] or abs(pitch[i])>50:continue
                a=ai[k];off=best_offset[i,a]
                if abs(pitch[i]-ANGLES[a])<7 or gain[k]<(1.45 if stance[i] else 4.):continue
                if filtered[k,a]<(5. if stance[i] else 14.):continue
                if np.linalg.norm(g['uv'][i,f,12]-g['uv'][i,1-f,12])<.18*g['scale'][i,f]:continue
                uv,normal=image_hypotheses(g,i,f)
                if np.linalg.norm(uv[a,21]-uv[a,1])<11:continue
                # If the line is degenerate, the far end is inferred by the
                # sequence. Do not turn an image-space point into an angle.
                proposed=uv[a,STATIONS]+normal[a]*OFFSETS[off]
                if not stance[i]:
                    steel=other[i,f];steel=steel[np.isfinite(steel).all(1)]
                    if len(steel)<3:continue
                    vect=proposed[1]-proposed[0];axis=vect/np.linalg.norm(vect)
                    pos=(steel-proposed[0])@axis
                    dist=np.abs((steel-proposed[0])@normal[a])
                    old_line=g['uv'][i,f]
                    prev=np.linalg.norm(steel[:,None]-old_line[None],axis=-1).min(1)
                    if np.ptp(pos)<.2*np.linalg.norm(vect) or np.median(dist)>3.7 or np.median(dist)+1.>=np.median(prev):continue
                target[i,f]=proposed
                weight[i,f]=min(1.,gain[k]/8)*min(1.,filtered[k,a]/12)
                kind[i,f]=1
    # Readings on exposed material carry across adjacent exposures only as
    # far as the textured boot tracks in both time directions in this shot.
    # Single tips, mixed boots and clipped steel cannot identify a bearing.
    ambiguous={26.36,36.78,41.7,68.28,91.84,113.84,131.5,145.12,173.24,175.42}
    marks=[(s,f,a,b,False) for s,f,a,b in SURVEY_READINGS if s not in ambiguous]
    marks.extend((s,0,a,b,True) for s,a,b in GLIDE if s not in HELD)
    for sec,f,a,b,full in marks:
        i=np.abs(g['pts']/12800.-sec).argmin()
        if np.any(np.array([a,b])<0) or np.any(np.array([a,b])>[1919,1079]):continue
        for sign in (-1,1):
            points=np.array([a,b],float);trust=1.
            for step in range(32):
                j=i+step*sign
                if not 0<=j<n or g['shot'][j]!=g['shot'][i]:break
                if step:
                    if g['support'][j,f]!=g['support'][i,f]:break
                    relative=g['rotation'][j,f]@g['rotation'][i,f].T
                    if np.trace(relative)<1.+2.*np.cos(np.radians(40)):break
                    row=j-1 if sign>0 else j
                    if quality[row,f]<.16:break
                    mat=warp[row,f] if sign>0 else cv2.invertAffineTransform(warp[row,f])
                    points=points@mat[:,:2].T+mat[:,2]
                    trust*=.90+.074*quality[row,f]
                strength=trust*(9. if full else 4.)*np.exp(-.5*(step/12.)**2)
                if step==0:strength*=12.
                if strength<.14:break
                if strength>weight[j,f]:
                    target[j,f]=points;weight[j,f]=strength;kind[j,f]=3 if full else 2
    # Across this directly observed glide, interpolate only the bearing and
    # the offset *relative to the moving shoe*. Source motion is substantial.
    # This bridges gaps in appearance tracking as the boot changes brightness.
    strong=[(s,np.array([a,b],float)) for s,a,b in GLIDE if s not in HELD]
    t=g['pts']/12800.;ii=np.array([abs(t-s).argmin() for s,_ in strong])
    U=np.array([u for _,u in strong])-g['uv'][ii,0,12,None]
    run=np.arange(ii[0],ii[-1]+1)
    interp=np.stack([np.interp(run,ii,a) for a in U.reshape(len(ii),4).T],axis=1).reshape(-1,2,2)
    target[run,0]=g['uv'][run,0,12,None]+interp
    weight[run,0]=10.;kind[run,0]=3
    terminal_goals(g,target,weight,kind)
    return target,weight,kind


def orient(axis, angles):
    pitch=Rotation.from_rotvec(axis*angles[:,:1]).as_matrix()
    yaw=Rotation.from_rotvec(np.c_[np.zeros((len(axis),2)),angles[:,1]]).as_matrix()
    return yaw@pitch


def track_fit(g,target,weight,kind,f):
    line=g['uv'][:,f];base=g['world'][:,f];jac=g['jac'][:,f]
    axis=g['axis'][:,f];w=weight[:,f].copy()
    n=len(w);idx=np.arange(n);times=g['pts']/12800.
    # A rapidly changing airborne runner may legitimately be almost
    # vertical. Preserve jumps and hand-to-blade contact in automatic fits.
    from joint_validation import JUMPS
    freeze=np.zeros(n,bool)
    for _,a,b in JUMPS:freeze|=(times>=a-.04)&(times<=b+.04)
    if f==0:
        with np.load(PARENT/'result.npz') as z:grip=json.loads(str(z['grasp_relations_json']))['grip_interval']
        freeze|=(g['pts']>=grip['start_pts']-256)&(g['pts']<=grip['end_pts']+256)
    w[freeze]=0
    # Preserve directly read clear side views from the previous solve.
    if f==1:
        for a,b in [(26.80,27.16),(45.32,45.66),(47.04,47.25),(156.35,158.06)]:
            freeze|=(times>=a)&(times<=b)
    w[freeze]=0
    if (OUT/'direction_evidence.npz').exists():
        with np.load(OUT/'direction_evidence.npz') as z:
            assert str(z['before'])==digest(PARENT/'candidate.npz')
            np.testing.assert_array_equal(z['pts'],g['pts'])
            signal=z['score'][:,f]
        with np.load(PARENT/'rail_readings.npz') as z:
            qual=z['weight'][:,f]
        # An independently visible, unbroken previous steel edge constrains
        # the pose as the boot rotates back into side view. Recheck BOTH
        # orientations on original pixels even if the texture tracker survived.
        known=(qual>.42).sum(1)>=3
        any_edge=(qual>.65).sum(1)>=2
        direct=(w>=12)|(kind[:,f]==3)
        supported=known&(signal[:,0]>2.5)&(signal[:,1]<signal[:,0]*1.13+1.6)
        preferable=any_edge&(signal[:,0]>signal[:,1]*1.27+1.7)
        # The explicitly known view is valid even when the hidden runner
        # edge itself has no contrast. Preserve nearby native semantic reads.
        visible_side=(qual>.52).sum(1)>=4
        visible_side&=(abs(g['pitch'][:,f])<13)&(signal[:,0]>6)
        old_observed=(supported|preferable|visible_side)&~direct
        old_observed|=(w==0)&known
    else:
        old_observed=np.zeros(n,bool)
    # Require temporal support before accepting an automatic steel ridge.
    auto=kind[:,f]==1
    w[auto]*=np.clip((gaussian_filter1d((w>0).astype(float),2)[auto]-.27)/.52,0,1)
    goal=target[:,f].copy()
    goal[old_observed]=line[old_observed][:,STATIONS]
    w[old_observed]=np.maximum(w[old_observed],9.)
    rel=base-base[:,12:13]
    def project(ang):
        moved=np.einsum('nij,nkj->nki',orient(axis,ang),rel)-rel
        return line+np.einsum('nkij,nkj->nki',jac,moved)
    flat=project(np.c_[np.radians(-g['pitch'][:,f]),np.zeros(n)])[:,STATIONS]
    # A partial visible segment identifies a line and a minimum extent.
    # Only the explicitly ordered entire-runner readings identify endpoints.
    reverse=(np.diff(goal,axis=1)[:,0]*np.diff(flat,axis=1)[:,0]).sum(1)<0
    reverse&=(kind[:,f]==2)&~old_observed;goal[reverse]=goal[reverse,::-1]
    # The fitted image hypotheses already follow the body-fixed material
    # order. A partially exposed runner can extend beyond either reading.
    observed=goal[:,1]-goal[:,0];length=np.linalg.norm(observed,axis=1)
    mix=(kind[:,f]==2)&~old_observed
    estimate=np.linalg.norm(flat[:,1]-flat[:,0],axis=1)
    ratio=np.maximum(1.,np.minimum(1.25,estimate/np.maximum(1.,length)))
    goal[mix]=goal[mix].mean(1,keepdims=True)+(goal[mix]-goal[mix].mean(1,keepdims=True))*ratio[mix,None,None]
    # Fit the orientation from the vector between the endpoints, independently
    # of any translation. A yaw correction changes projected length at
    # foreshortened views. A pitch correction changes the vertical component.
    angle=np.zeros((n,2));span=goal[:,1]-goal[:,0];rad=.0002
    unitw=np.clip(w,0,1)*np.where(kind[:,f]>=2,1.,.73)
    for step in range(10):
        uv=project(angle);current=uv[:,21]-uv[:,1]
        derivatives=[]
        for move in ([rad,0.],[0.,rad]):
            du=project(angle+move)-uv
            derivatives.append((du[:,21]-du[:,1])/rad)
        J=np.stack(derivatives,axis=-1)
        prior=np.stack([np.full(n,3.),np.where(kind[:,f]==1,24.,5.)],axis=1)
        H=np.einsum('nji,njk->nik',J,J)*unitw[:,None,None]+np.eye(2)*prior[:,None,:]**2
        rhs=np.einsum('nji,nj->ni',J,span-current)*unitw[:,None]-prior**2*angle
        delta=np.linalg.solve(H,rhs[...,None])[...,0]
        angle+=np.clip(delta,-.12,.12)
    # Smoothing the innovation in a single global continuous path prevents
    # one-frame switches between steel and a nearby sole. The clean source
    # readings carry both sides of a brief end-on interval.
    D1=sparse.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n),format='csr')
    D2=sparse.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n),format='csr')
    fidelity=np.where(w>0,np.minimum(w,55),.13)
    fidelity[freeze]=1.e5
    H=sparse.diags(fidelity)+3.*(D1.T@D1)+45.*(D2.T@D2)
    def smooth(value):
        return spsolve(H.tocsc(),fidelity[:,None]*value)
    angle=smooth(angle);angle[freeze]=0
    uv=project(angle)[:,STATIONS]
    offset=goal.mean(1)-uv.mean(1)
    # The centre of a partial stroke need not coincide with the centre of
    # the full cutter. Trust its normal and require coverage along its tangent.
    tang=span/np.maximum(1.,np.linalg.norm(span,axis=1,keepdims=True))
    along=(offset*tang).sum(1)
    allowance=np.maximum(0.,(np.linalg.norm(uv[:,1]-uv[:,0],axis=1)-length)/2)
    offset[mix]-=tang[mix]*np.clip(along,-allowance,allowance)[mix,None]
    offset[w<=0]=0
    offset=smooth(offset)
    offset[freeze]=0
    rot=orient(axis,angle)
    # Back-project a screen correction through the full calibrated Jacobian.
    # Keep the previous depth unless exact bone reach needs a ray adjustment.
    shift=np.einsum('nij,nj->ni',np.linalg.pinv(jac[:,12]),offset)
    with np.load(PARENT/'trajectory.npz') as z:anchor=z['csk_anchor'][f]
    oldrot=g['rotation'][:,f];r=rot@oldrot
    center=base[:,12];o=center+shift+np.einsum('nij,nj->ni',rot,g['origin'][:,f]-center)
    with np.load(PARENT/'result.npz') as z:hip=z['native22_world_mid'][:,1+f]
    with np.load(PARENT/'trajectory.npz') as z:
        bones=z['csk_bones'][1:,f];reach=np.linalg.norm(bones,axis=1).sum()*float(z['csk_ratio'])
        original_o=z['csk_origin'][:,f];original_r=z['csk_rotation'][:,f]
    leg=o+r@anchor-hip
    ray=np.cross(jac[:,12,0],jac[:,12,1]);ray/=np.linalg.norm(ray,axis=1,keepdims=True)
    dot=(ray*leg).sum(1);disc=dot**2+reach**2-(leg*leg).sum(1)
    needed=np.linalg.norm(leg,axis=1)>reach
    distance=np.where(needed,-dot+np.sign(dot)*np.sqrt(np.maximum(disc,0)),0.)
    # Limit an unconstrained depth displacement at a grazing ray/sphere
    # intersection. The articulated leg realizes the remaining correction.
    # A grazing viewing ray can change which sphere intersection is closest.
    # Reconcile depth across exposures before applying it to a moving foot.
    depth=ray*np.clip(distance,-.065,.065)[:,None]
    depth=gaussian_filter1d(depth,3.3,axis=0)
    move=shift+depth
    # Fit the actual moving steel centre. A large angular correction must
    # not introduce a reversal of a material point between two photographs.
    # Only the image-supported neighbourhood enters the motion residual.
    D3=sparse.diags([-np.ones(n-3),3*np.ones(n-3),-3*np.ones(n-3),np.ones(n-3)],
                    [0,1,2,3],shape=(n-3,n),format='csr')
    influence=gaussian_filter1d(np.where(old_observed,0.,np.minimum(w,1.)),4.)
    dyn=D3.T@sparse.diags(80.*influence[1:-2])@D3
    data=np.where(freeze,1.e6,1.+np.clip(w,0,10)*.25)
    system=sparse.diags(data)+8.*(D2.T@D2)+dyn
    move=spsolve(system.tocsc(),data[:,None]*move-dyn@center)
    o+=move-shift
    active=(np.max(abs(angle),axis=1)>1.e-5)|(np.linalg.norm(move,axis=1)>.00001)
    active&=~freeze
    o[~active]=original_o[~active];r[~active]=original_r[~active]
    log('foot_fit',foot=f,automatic=int(((w>0)&auto&~old_observed).sum()),
        source_track=int(((w>0)&~auto&~old_observed).sum()),verified_prior=int(old_observed.sum()),
        corrected=int(active.sum()),max_turn_deg=float(np.degrees(np.max(abs(angle)))))
    return o,r,angle,active


def line_error(line, points):
    points=np.asarray(points,float)
    v=np.diff(line,axis=0)
    delta=points[:,None]-line[None,:-1]
    alpha=((delta*v).sum(-1)/(v*v).sum(-1).clip(.000001)).clip(0,1)
    distance=np.linalg.norm(delta-alpha[...,None]*v,axis=-1).min(-1)
    u=points[1]-points[0];s=line[21]-line[1]
    cos=abs(u@s)/max(1.e-8,np.linalg.norm(u)*np.linalg.norm(s))
    return dict(angle_deg=float(np.degrees(np.arccos(np.clip(cos,0,1)))),distance_px=distance.tolist())


def withheld_checks(folder):
    with np.load(OUT/'geometry.npz') as z:old=z['uv'];t=z['pts']/12800.
    with np.load(folder/'axial_reprojection.npz') as z:
        after=z['uv'];key=str(z['model'])
    note=json.loads((folder/'axial_review.json').read_text('utf8'))
    assert note['model_sha256']==key==digest(folder/'candidate.npz')
    checks=[]
    for sec,f,points in CHECK_PIXELS:
        i=abs(t-sec).argmin()
        row=dict(seconds=sec,foot=f,pixels=points)
        for name,data in [('previous',old),('current',after)]:
            line=data[i,f]
            if len(points)==2:row[name]=line_error(line,points)
            else:
                station=-1 if sec==25.84 else 0
                row[name]=dict(terminal_px=float(np.linalg.norm(line[station]-points[0])))
        checks.append(row)
    note['additional_native_readback']=checks
    write(folder/'axial_review.json',note)


def review(folder=OUT):
    from rail_source_fit import geometry
    actual=geometry(folder);pts=actual['pts'];t=pts/12800.
    with np.load(OUT/'geometry.npz') as z:old=z['uv'];scale=z['scale'];shot=z['shot'];support=z['support'];aspect=z['aspect']
    with np.load(folder/'axial_targets.npz') as z:weight=z['weight'];kind=z['kind']
    new=actual['line'];key=digest(folder/'candidate.npz')
    rows=[]
    for sec,f,a,b,section in ([(s,0,a,b,'glide') for s,a,b in GLIDE]+[(s,f,a,b,'survey') for s,f,a,b in SURVEY_READINGS]):
        i=abs(t-sec).argmin()
        if max(a[1],b[1])>=1080:continue
        rows.append(dict(seconds=sec,foot=int(f),section=section,withheld=sec in HELD,
                         previous=line_error(old[i,f],[a,b]),current=line_error(new[i,f],[a,b])))
    np.savez_compressed(folder/'axial_reprojection.npz',pts=pts,uv=new,model=key)
    tips=[]
    for sec,f,x,y,front in TERMINALS:
        i=abs(t-sec).argmin();station=-1 if front else 0
        tips.append(dict(seconds=sec,foot=f,visible='toe' if front else 'tail',uv=[x,y],
                         previous_px=float(np.linalg.norm(old[i,f,station]-[x,y])),
                         current_px=float(np.linalg.norm(new[i,f,station]-[x,y]))))
    with np.load(OUT/'source_scores.npz') as z:seen=z['seen']
    note=dict(model_sha256=key,previous_sha256=digest(PARENT/'candidate.npz'),source_seconds=t[[0,-1]].tolist(),
              frames=len(t),raw_native_foot_exposures_searched=seen.sum(0).tolist(),terminal_readings=tips,
              original_readings=rows,shots={})
    for k in np.unique(shot):
        mask=shot==k
        note['shots'][str(k)]=dict(exposures=int(mask.sum()),measured=(weight[mask]>0).sum(0).tolist(),
            end_on=(aspect[mask]<.72).sum(0).tolist(),free_measured=((weight[mask]>0)&~support[mask]).sum(0).tolist())
    write(folder/'axial_review.json',note)
    withheld_checks(folder)
    for r in rows:
        if r['section']=='glide':print(r,flush=True)
    # Inspect actual source motion and both outputs on their native pixel
    # grids, including regions where an automatic choice moved the most.
    change=np.linalg.norm(new-old,axis=-1).max(2)
    automatic=[]
    for i,f in np.dstack(np.unravel_index(np.argsort(-change.ravel()),change.shape))[0]:
        if kind[i,f]==1 and all(abs(j-i)>24 or s!=f for j,s in automatic):
            automatic.append((i,f))
        if len(automatic)==55:break
    sets=dict(glide=[(abs(t-s).argmin(),0) for s in np.arange(52.08,53.37,.06)],
              terminals=[(abs(t-r['seconds']).argmin(),r['foot']) for r in tips],
              auto=automatic,survey=[(abs(t-r['seconds']).argmin(),r['foot']) for r in rows if r['section']=='survey'])
    reader=SourceVideo(meta['source']['path'],(1,12800))
    for group,cases in sets.items():
        tiles=[]
        for i,f in cases:
            tile=np.zeros((125,435,3),'u1');raw=reader.read(int(pts[i]))[:,:,::-1]
            xy=np.rint((old[i,f,12]+new[i,f,12])*.5).astype(int)
            size=int(np.clip(.31*scale[i,f],65,170));start=xy-size//2;stop=start+size
            a=np.maximum(start,[0,0]);b=np.minimum(stop,[1920,1080]);crop=np.full((size,size,3),100,'u1')
            if np.all(b>a):crop[a[1]-start[1]:b[1]-start[1],a[0]-start[0]:b[0]-start[0]]=raw[a[1]:b[1],a[0]:b[0]]
            crop=cv2.resize(crop,(125,125))
            for j,line in enumerate([None,old[i,f],new[i,f]]):
                frame=crop.copy()
                if line is not None:cv2.polylines(frame,[np.int32(np.rint((line-start)*125/size))],False,(25,130,235),1,cv2.LINE_AA)
                tile[:,j*145:j*145+125]=frame
            cv2.putText(tile,f'{t[i]:.2f} {"LR"[f]}',(2,13),0,.41,(0,0,195),1)
            tiles.append(tile)
        for j in range(0,len(tiles),15):
            page=tiles[j:j+15]
            while len(page)%3:page.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(folder/f'check_{group}_{j}.jpg'),np.vstack([np.hstack(page[k:k+3]) for k in range(0,len(page),3)]))
    reader.close()
    log('reviewed',sha256=key,source_rows=len(rows))


def support_depth(g,origin,rot,active):
    # One shared displacement for the body and both shoes. With a shallow
    # camera the visible runner can be correctly oriented yet too high in
    # world space. Resolve coarse excess in the viewing direction, retaining
    # the shot's original pixel-derived tolerance and a finite depth prior.
    with np.load(PARENT/'raw_profiles.npz') as z:local=z['local']
    with np.load(WORK/'visible_programme'/'feet_fit.npz') as z:band=z['band_px']
    h=(origin[:,:,None,2]+np.einsum('nfi,fki->nfk',rot[:,:,2],local)).min(2)
    before=g['world'][:,:,:,2].min(2)
    scale=np.linalg.norm(g['jac'][:,:,12,:,2],axis=-1)
    tolerance=band[:,None]/np.maximum(1.,scale)
    stance=g['support']; t=g['pts']/12800.
    normal=g['jac'][:,:,12];v=np.cross(normal[:,:,0],normal[:,:,1])
    v/=np.maximum(1.e-8,np.linalg.norm(v,axis=2,keepdims=True))
    v*=np.where(v[:,:,2:3]>0,-1.,1.)
    limit=np.maximum(tolerance,abs(before))
    excess=h-np.clip(h,-limit,limit)
    valid=stance&active
    selected=valid.any(1)
    ray=(v*valid[:,:,None]).sum(1)/np.maximum(1,valid.sum(1))[:,None]
    # Work with a world vector so a cut cannot teleport the skater to a new
    # camera ray. Softly cap depth leverage where geometry is very shallow.
    desired=-np.sum(excess*valid,axis=1)/np.maximum(1,valid.sum(1))
    depth=desired*ray[:,2]/(ray[:,2]**2+.028**2)
    move=ray*(.26*np.tanh(depth/.26))[:,None]
    move=gaussian_filter1d(move,7.5,axis=0)
    from joint_validation import JUMPS
    phase=np.ones(len(t))
    for _,a,b in JUMPS:
        u=np.clip(np.maximum(a-.04-t,t-b-.04)/.22,0,1)
        phase=np.minimum(phase,u*u*(3-2*u))
    move*=phase[:,None]
    # Translate roots on their actual spline basis, matching the controls
    # used by both the complete body and the compact skate evaluator.
    with np.load(PARENT/'trajectory.npz') as z:knots=z['knots'];ratio=float(z['csk_ratio'])
    knots_at=(knots[1:-3]+knots[2:-2]+knots[3:-1])/3
    elapsed=t-t[0];values=CubicSpline(elapsed,move,axis=0,bc_type='natural')(knots_at.clip(elapsed[0],elapsed[-1]))
    controls=spsolve(BSpline.design_matrix(knots_at,knots,3).tocsc(),values/ratio)
    log('support_depth',soft_band_px=np.percentile(band,[0,50,100]).tolist(),
        shared_depth_max_m=float(np.max(np.linalg.norm(move,axis=1))))
    return move,controls


def fit(destination=OUT):
    destination.mkdir(exist_ok=True)
    with np.load(OUT/'geometry.npz') as z:g=dict(z)
    target,weight,kind=observed_lines(g)
    sides=[track_fit(g,target,weight,kind,f) for f in (0,1)]
    origin,rot,angles,active=[np.stack([s[k] for s in sides],axis=1) for k in range(4)]
    move,controls=support_depth(g,origin,rot,active)
    origin+=move[:,None]
    np.savez_compressed(destination/'axial_targets.npz',pts=g['pts'],source_uv=target,weight=weight,
                        kind=kind,angles=angles,active=active,shared_depth_m=move,parent=digest(PARENT/'candidate.npz'))
    desc=dict(parent=str(PARENT),parent_sha256=digest(PARENT/'candidate.npz'),source_target_sha256=digest(destination/'axial_targets.npz'),
              stages='Original native steel ridges, foreshortening visibility, temporal same-shoe transport, calibrated six-axis shoe pose through leg FK.',
              held_original_seconds=sorted(HELD))
    summary=json.loads((PARENT/'fit_summary.json').read_text('utf8'));summary['axial_steel_refit']=desc
    src=json.loads((PARENT/'source.json').read_text('utf8'));src['single_programme_joint_trajectory']=summary
    write(destination/'source.json',src);write(destination/'fit_summary.json',summary)
    for name in ('candidate','trajectory'):
        with np.load(PARENT/(name+'.npz')) as z:packet=dict(z)
        packet.update(csk_origin=origin,csk_rotation=rot)
        if name=='candidate':
            packet['source_evidence_sha256']=digest(destination/'source.json')
            packet['axial_steel_fit_json']=json.dumps(desc)
            for k in ('absolute_position_controls','absolute_seed_position_controls'):
                packet[k]=packet[k]+controls
        else:
            packet['candidate_sha256']=digest(destination/'candidate.npz')
            packet['position']=packet['position']+controls
        tmp=destination/(name+'.pending.npz');np.savez_compressed(tmp,**packet);tmp.replace(destination/(name+'.npz'))
    for name in ('modes.npz','visible_observations.npz'):
        shutil.copy2(PARENT/name,destination/name)
    log('saved',sha256=digest(destination/'candidate.npz'),folder=str(destination))


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['prepare','read','terminals','fit','review','compare-pixels'])
    args=cli.parse_args()
    {'prepare':prepare,'read':read,'terminals':terminals,'fit':fit,'review':review,'compare-pixels':compare_pixels}[args.stage]()
