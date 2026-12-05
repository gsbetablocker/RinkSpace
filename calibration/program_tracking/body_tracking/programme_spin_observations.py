"""Interpolate photographed spin landmarks through occlusions in the measured rotating frame."""
import numpy as np
from scipy.interpolate import PchipInterpolator


def interpolate_marks(times, phase, reference, observations, weights, pivot, spin_gain):
    """Estimate missing marks from usable exposures only, with local and repeated-view support."""
    result=reference.copy()
    certainty=np.zeros(weights.shape)
    for k in range(reference.shape[1]):
        xy=observations[:,k]-pivot
        valid=(weights[:,k]>.14)&np.isfinite(xy).all(1)
        if valid.sum()<5:continue
        good=np.flatnonzero(valid)
        for i in range(len(times)):
            near=np.abs(times[good]-times[i])<1.55
            idx=good[near]
            if len(idx)<7:continue
            dt=times[idx]-times[i]
            delta=phase[idx]-phase[i]
            # A projected rotating point follows first harmonics. A second
            # harmonic accommodates the viewing angle and mild rocking.
            design=np.column_stack((np.ones(len(idx)),np.cos(delta),np.sin(delta),
                np.cos(2*delta),np.sin(2*delta),dt,dt*np.cos(delta),dt*np.sin(delta)))
            w0=weights[idx,k]*np.exp(-.5*(dt/.52)**2)
            w=w0.copy()
            for _ in range(3):
                normal=(design.T*w)@design+np.diag([.002,.002,.002,.16,.16,.40,.40,.40])
                coef=np.linalg.solve(normal,(design.T*w)@xy[idx])
                difference=xy[idx]-design@coef
                w=w0/np.maximum(1,np.linalg.norm(difference,axis=1)/12)**1.5
            pred=coef[[0,1,3]].sum(0)
            close=(abs(dt)<.25)&(np.linalg.norm(difference,axis=1)<45)&(weights[idx,k]>.28)
            before=np.flatnonzero(close&(dt<0))[-3:]
            after=np.flatnonzero(close&(dt>0))[:3]
            if len(before) and len(after):
                left,right=before[-1],after[0]
                select=np.r_[before,after]
                residual=PchipInterpolator(dt[select],difference[select],axis=0)(0.)
                local=reference[i,k]+PchipInterpolator(dt[select],
                    observations[idx[select],k]-reference[idx[select],k],axis=0)(0.)
                extent=max(-dt[left],dt[right])
                # Across fast rotations nearest-frame extrapolation is biased
                # toward the inside of the arc. Interpolate residuals on the arc.
                blend=spin_gain[i]*np.clip((.32-extent)/.19,0,1)
                result[i,k]=blend*(pred+residual+pivot[i])+(1-blend)*local
                certainty[i,k]=min(weights[idx[left],k],weights[idx[right],k])*np.exp(-extent/.24)
            elif spin_gain[i]>.7:
                result[i,k]=pred+pivot[i]
                certainty[i,k]=.30*min(1,w.sum()/7)
    return result,certainty

def track_native_marks(images, origins, reference, anchors, confidence, radius):
    """Propagate original-image landmarks in both directions with translation and round-trip checks."""
    import cv2

    cv2.setNumThreads(1)
    gray = [cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY) for tile in images]
    estimates = [[] for _ in gray]
    for seed in np.flatnonzero(confidence > 0):
        centre = anchors[seed] - origins[seed]
        if not np.all(np.isfinite(centre)):
            continue
        estimates[seed].append((anchors[seed], 10*confidence[seed]))
        for sign in (-1, 1):
            strength = confidence[seed]
            position = centre.astype('f')
            for lag in range(1, 15):
                i = seed+(lag-1)*sign
                j = i+sign
                if j<0 or j>=len(gray):
                    break
                mask = np.zeros_like(gray[i])
                cv2.circle(mask, tuple(np.rint(position).astype(int)), radius, 255, -1)
                features = cv2.goodFeaturesToTrack(gray[i], 28, .018, 3, mask=mask)
                if features is None or len(features)<3:
                    break
                prior = (reference[j]-origins[j])-(reference[i]-origins[i])
                options = dict(winSize=(17,17), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
                forward, ok, _ = cv2.calcOpticalFlowPyrLK(gray[i],gray[j],features,
                    (features+prior.astype('f')).copy(),**options)
                back, done, _ = cv2.calcOpticalFlowPyrLK(gray[j],gray[i],forward,features.copy(),**options)
                move=(forward-features).reshape(-1,2)
                usable=(ok[:,0]>0)&(done[:,0]>0)&(np.linalg.norm(back-features,axis=2)[:,0]<1.8)
                usable&=np.linalg.norm(move-prior,axis=1)<24
                if usable.sum()<3:
                    break
                shift=np.median(move[usable],axis=0)
                usable&=np.linalg.norm(move-shift,axis=1)<4.
                if usable.sum()<3:
                    break
                shift=np.median(move[usable],axis=0)
                position=position+shift
                if (position<4).any() or (position>=np.array(gray[j].shape[::-1])-4).any():
                    break
                strength*=.95*min(1,.78+.06*usable.sum())
                if strength<.10:
                    break
                estimates[j].append((position+origins[j],strength*np.exp(-.5*(lag/6.)**2)))
    target=reference.copy()
    weight=np.zeros(len(gray))
    for i,values in enumerate(estimates):
        if not values:
            continue
        xy=np.asarray([v[0] for v in values])
        w=np.asarray([v[1] for v in values])
        # Use mutual agreement among nearby exposure tracks to reject
        # background features on the boards or the official behind the boot.
        d=np.linalg.norm(xy[:,None]-xy[None],axis=2)
        strength=np.exp(-.5*(d/10.)**2)@w
        support=w*np.exp(-.5*(d[np.argmax(strength)]/10.)**2)
        predicted=np.average(xy,axis=0,weights=support)
        if np.linalg.norm(predicted-reference[i])<65:
            target[i]=predicted
            weight[i]=min(1,support.sum()/1.25)
    return target,weight

def native_runner_edges(images, origins, projected, active):
    """Read the lower steel stripe, using local contrast on *both* sides of the blade."""
    import cv2
    from scipy.ndimage import gaussian_filter1d

    result=projected.copy()
    quality=np.zeros(len(images))
    xs=np.arange(images.shape[2])
    for i in np.flatnonzero(active):
        guess=projected[i]-origins[i]
        middle=guess.mean(0)
        span=abs(guess[1,0]-guess[0,0])
        if not (18<span<155 and 0<middle[0]<len(xs)):
            continue
        g=cv2.GaussianBlur(cv2.cvtColor(images[i],cv2.COLOR_BGR2GRAY).astype('f'),(0,0),1.05)
        h=len(g)
        amplitude=max(12,span*.57)
        support=np.exp(-.5*((xs-middle[0])/amplitude)**4)
        rows=np.arange(max(12,int(middle[1]-31)),min(h-12,int(middle[1]+35)))
        if not len(rows):
            continue
        choices=[]
        for slope in (-.24,-.16,-.08,0.,.08,.16,.24):
            y=np.rint(rows[:,None]+slope*(xs-middle[0])).astype(int).clip(11,h-12)
            line=g[y,xs]
            above=(g[y-5,xs]+g[y-8,xs])/2-line
            below=(g[y+5,xs]+g[y+8,xs])/2-line
            # A boot heel is a dark block with one horizontal edge. Real
            # steel normally has brighter ice or a gap above and below.
            ridge=np.maximum(0,np.minimum(above,below))+.22*np.maximum(0,below).clip(0,12)
            score=(np.minimum(ridge,13)*support).sum(1)
            score*=np.exp(-.5*((rows-middle[1])/27)**2+.009*(rows-middle[1]))
            k=score.argmax()
            choices.append((score[k],ridge[k],y[k],slope))
        value,profile,y,_=max(choices,key=lambda r:r[0])
        profile=gaussian_filter1d(profile,1.5)
        xmin,xmax=np.sort(guess[:,0])
        near=(xs>xmin-23)&(xs<xmax+23)
        if not near.any():
            continue
        threshold=max(.9,.17*np.percentile(profile[near],92))
        mask=((profile>threshold)&near).astype(np.uint8)[None]
        solid=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((1,11),np.uint8))[0]
        spans=np.flatnonzero(np.diff(np.r_[0,solid,0].astype(int))).reshape(-1,2)
        if not len(spans):
            continue
        lo,hi=max(spans,key=lambda s:np.minimum(profile[s[0]:s[1]],12).sum()*np.exp(-.5*((np.mean(s)-middle[0])/26)**2))
        hi-=1
        if min(lo,len(xs)-1-hi)<2 or hi-lo<.47*span or hi-lo>1.6*span+6:
            continue
        ends=np.array([[lo,y[lo]],[hi,y[hi]]])+origins[i]
        result[i]=ends if guess[1,0]>guess[0,0] else ends[::-1]
        quality[i]=np.clip((value/max(26,span)-1.3)/4.0,0,1)*np.exp(-.5*((hi-lo-span)/(14+.14*span))**2)
    return result,quality

def match_boot_outline(images, backgrounds, origins, shell, active, *, oriented=False):
    """Translate the projected leather against its moving, low-saturation source silhouette."""
    import cv2

    centres=shell.mean(1)
    target=centres.copy()
    weight=np.zeros(len(images))
    corners=shell.copy()
    for i in np.flatnonzero(active):
        current=images[i].astype('f')
        backdrop=backgrounds[i].astype('f')
        light=current.mean(2)
        saturation=current.max(2)-current.min(2)
        difference=np.linalg.norm(current-backdrop,axis=2)
        white=np.clip((light-65)/70,0,1)*np.exp(-.5*(saturation/24.)**2)
        evidence=white*np.clip((difference-5.)/31.,0,1)
        xy=shell[i]-origins[i]
        poses=[]
        for angle in (np.arange(-45,46,9) if oriented else (0.,)):
            radians=np.deg2rad(angle)
            rot=np.array([[np.cos(radians),np.sin(radians)],[-np.sin(radians),np.cos(radians)]])
            rotated=(xy-xy.mean(0))@rot+xy.mean(0)
            hull=cv2.convexHull(np.rint(rotated).astype(np.int32))
            x,y,width,height=cv2.boundingRect(hull)
            if min(width,height)<14 or max(width,height)>145:
                continue
            pad=9
            mask=np.zeros((height+2*pad,width+2*pad),np.uint8)
            cv2.fillConvexPoly(mask,hull-[x-pad,y-pad],1)
            foreground=cv2.erode(mask,np.ones((3,3),np.uint8)).astype('f')
            rim=(cv2.dilate(mask,np.ones((15,15),np.uint8))-mask).astype('f')
            kernel=foreground/max(foreground.sum(),1.)-.72*rim/max(rim.sum(),1.)
            score=cv2.matchTemplate(evidence.astype('f'),kernel,cv2.TM_CCORR)
            yy,xx=np.indices(score.shape)
            dx,dy=xx-(x-pad),yy-(y-pad)
            score-=.052*((dx/22.)**2+(dy/18.)**2)
            score[(abs(dx)>35)|(abs(dy)>33)]=-1
            a,b=np.unravel_index(score.argmax(),score.shape)
            strength=score[a,b]-.032*(angle/35.)**2
            if strength<.13:
                continue
            shift=np.array([dx[a,b],dy[a,b]])
            poses.append((strength,angle,shift,score,dx,dy,rotated))
        if not poses:
            continue
        strength,angle,shift,score,dx,dy,rotated=max(poses,key=lambda item:item[0])
        # A transition between two equally plausible components (arm or
        # background) does not determine a reliable shoe translation.
        separate=score[(dx-shift[0])**2+(dy-shift[1])**2>18**2]
        peak=strength-separate.max(initial=-1)
        corners[i]=rotated+origins[i]+shift
        target[i]+=shift
        weight[i]=np.clip((strength-.12)/.28,0,1)*np.clip(peak/.12,0,1)
    return (target,weight,corners) if oriented else (target,weight)
