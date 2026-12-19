"""Separate identity on a continuous stripe from conflicts with a finite patch or a painted contour."""
from __future__ import annotations

import numpy as np

from .ptz_continuity import sustained, temporal_component
from .ptz_identity_policy import occupied
from .ptz_inputs import require
from .ptz_junctions import read_centres
from .ptz_lanes import H, START, CHORD, OFFSETS


def profiles(a):
    z = read_centres(a)
    # On wide material, require two strong flanks from the wider search as well.
    score = a["score"]
    broad = a["strong"] & (score[...,2] >= 10.) & (score[...,2] <= 23.) & (abs(score[...,0]) <= 6.)
    wide = broad & (abs(z["centre"]-score[...,0]) <= 2.)
    for j,key in enumerate(("centre","contrast","width")):
        z[key][wide] = score[...,j][wide]
    z["direct"] |= wide
    z["tint"] = a["color"][...,1]-a["color"][...,0]
    return z


def finite_patch(a, z):
    """Check an unmasked, compact red chord with visible decay beyond both ends."""
    shape = a["times"].shape
    passed = np.zeros(shape,bool)
    ends = np.full(shape+(2,),np.nan)
    tint = np.full(shape,np.nan)
    for j in np.flatnonzero(a["family"] == "spot"):
        for h in np.flatnonzero(a["times"][j]>=0):
            sel = (j,h,slice(START,None))
            safe = a["safe"][sel]
            contrast = z["contrast"][sel]
            valid = z["direct"][sel] & (contrast>=4.) & (abs(z["centre"][sel])<=6.)
            # Locate each connected component from the image. Neither the model nor
            # the old lane length specifies where the two ends should be.
            groups = np.flatnonzero(valid)
            if len(groups)<7:
                continue
            for run in np.split(groups,np.flatnonzero(np.diff(groups)>2)+1):
                if len(run)<7 or CHORD[run[0]]>.04 or CHORD[run[-1]]<-.04:
                    continue
                first, last = run[0],run[-1]
                if (first<3 or last+3>=len(CHORD) or not safe[first-3:last+4].all()
                        or not .26<=CHORD[last]-CHORD[first]<=.94):
                    continue
                peak = np.median(contrast[run])
                flank = np.minimum(a["score"][sel][:,1],contrast)
                if (peak<5. or max(np.median(flank[first-3:first]),np.median(flank[last+1:last+4]))>.64*peak):
                    continue
                xy = a["base"][sel]
                axis = xy[last]-xy[first]
                length = np.linalg.norm(axis)
                unit = axis/max(length,1.e-9)
                along = (a["base"][j,h,0]-xy[first])@unit
                if length<36. or not 1.<=along<=length-1.:
                    continue
                colour = np.median(z["tint"][sel][run])
                if colour < .55:
                    continue
                passed[j,h] = True
                ends[j,h] = [CHORD[first],CHORD[last]]
                tint[j,h] = colour
                break
    return passed,ends,tint


def span(x,mask):
    return np.where(mask.any(2),np.max(np.where(mask,x,-np.inf),2)-np.min(np.where(mask,x,np.inf),2),0.)


def contour_support(a,z,distance,old):
    """A widening area and a band around a ring have different tests from a stroke."""
    sl = slice(START,None)
    safe = a["safe"][:,:,sl]
    y = a["raw"][:,:,sl,:3,:].mean(-2,dtype=np.float32)
    left,right = y[...,:4].mean(-1),y[...,-4:].mean(-1)
    inner = y[...,21:28].mean(-1)
    depth = np.minimum(left,right)-inner
    # Measure the contiguous depression from inside out, not the width of an
    # isolated minimum within a large flat region.
    dark = y < (np.minimum(left,right)+inner)[...,None]*.5
    breadth = (np.logical_and.accumulate(dark[...,24::-1],-1).sum(-1)
               + np.logical_and.accumulate(dark[...,25:],-1).sum(-1))
    reach = safe.copy()
    mid = len(OFFSETS)//2
    reach[:,:,:mid] = np.logical_and.accumulate(safe[:,:,mid::-1],2)[:,:,1:][:,:,::-1]
    reach[:,:,mid:] = np.logical_and.accumulate(safe[:,:,mid:],2)
    remote = reach & (distance>=25.) & (distance<=210.)
    blue = remote & (depth>=4.) & (breadth>=10) & (z["tint"][:,:,sl]<=-.8)
    # Require two separated parts of the fill and a systematic change in breadth.
    def difference(data,mask):
        def moments(side):
            m = mask & side
            return np.where(m,data,0.).sum(2)/np.maximum(m.sum(2),1)
        return abs(moments(OFFSETS>0)-moments(OFFSETS<0))
    def both(mask):
        return np.minimum((mask & (OFFSETS>0)).sum(2),(mask & (OFFSETS<0)).sum(2))
    widening = difference(breadth,blue)
    area = (both(blue)>=3) & (blue.sum(2)>=11) & (widening>=3.)
    # Both distant sectors of the ring must be present. The ring contour itself
    # is not observed by a reading at the middle of a band.
    ring = (remote & z["direct"][:,:,sl] & (z["contrast"][:,:,sl]>=4.)
            & (abs(z["centre"][:,:,sl])<=2.5) & (distance>=55.))
    separated = difference(old,ring)
    arc = (both(ring)>=4) & (ring.sum(2)>=14) & (separated>=7.)
    return dict(blue=blue,area=area,widening=widening,ring=ring,arc=arc,separation=separated)


def measure(a,z):
    sl = slice(START,None)
    base,n = a["base"][:,:,sl],a["normal"][:,:,sl]
    pos = base+n*z["centre"][:,:,sl,None]
    offset = z["centre"][:,:,sl]
    width = z["width"][:,:,sl]
    good = z["direct"][:,:,sl] & (z["contrast"][:,:,sl]>=4.) & (abs(offset)<=5.)
    # Remote evidence must lie outside a 30 px hole around the point being tested.
    delta = pos-a["base"][:,:,0,None]
    distance = np.linalg.norm(delta,axis=-1)
    valid = good & (distance>=30.) & (distance<=210.)
    valid &= abs(width-z["width"][:,:,0,None]) <= np.maximum(2.8,z["width"][:,:,0,None]*.36)
    # Do not join through a masked or unmeasured gap of three stations.
    mid = len(OFFSETS)//2
    reach = np.zeros_like(good)
    for direction in (1,-1):
        run = np.zeros(good.shape[:2],int)
        active = np.ones_like(run,bool)
        for j in range(mid,len(OFFSETS) if direction>0 else -1,direction):
            run = np.where(good[:,:,j],0,run+1)
            active &= (run<3) & a["safe"][:,:,START+j]
            reach[:,:,j] = active
    valid &= reach
    count = valid.sum(2)
    def mean(v):
        return np.where(valid,v,0.).sum(2)/np.maximum(count,1)
    def std(v):
        return np.sqrt(mean((v-mean(v)[:,:,None])**2))
    # Free translations on both explanations. Only direction and shape decide here.
    old = np.sum(delta*a["normal"][:,:,3,None],axis=-1)
    old_rms,rms = std(old),std(offset)
    bias = mean(offset)
    extent = span(OFFSETS[None,None,:]+np.zeros_like(offset),valid)
    trend = ((count>=8) & (extent>=90.) & (rms<=1.25) & (abs(bias)<=4.5)
             & (old_rms>=3.) & (old_rms>=3.*rms))
    tint = mean(z["tint"][:,:,sl])
    contours = contour_support(a,z,distance,old)
    spot,ends,red = finite_patch(a,z)
    return dict(trend=trend, offset=bias, rms=rms, old_rms=old_rms, count=count, extent=extent,
                spot=spot, ends=ends, tint=tint, spot_tint=red, valid=valid, **contours)


def classify(a,z,b,k=0):
    """The two displaced controls keep the same remote context as the real pixel."""
    family = a["family"]
    centre = z["centre"][:,:,k]
    colour = z["tint"][:,:,k]
    width = z["width"][:,:,k]
    gap = a["alt_gap"].max(1)
    base = a["base"][:,:,START+len(OFFSETS)//2]
    normal = a["normal"][:,:,START+len(OFFSETS)//2]
    local = a["base"][:,:,k]+centre[...,None]*a["normal"][:,:,k]
    extrapolate = abs(np.sum((local-base)*normal,-1)-b["offset"])
    good = (a["safe"][:,:,k] & z["direct"][:,:,k] & (abs(centre)<=2.)
            & (z["contrast"][:,:,k]>=5.) & a["live"][:,:,k]
            & (abs(a["score"][:,:,k,0])<=2.) & (a["score"][:,:,k,1]>=5.)
            & (abs(width-width[:,H,None])<=np.maximum(2.8,.33*width[:,H,None])))
    direct = good[:,H] & (abs(centre[:,H])<=1.5) & (abs(a["score"][:,H,k,0])<=1.75)
    trace = good & b["trend"] & (extrapolate<=1.5)
    spot,area = family=="spot",family=="area"
    house = family=="house"
    trace[house] = (good & b["arc"])[house]
    trace[spot] = (good & b["spot"] & (colour>=.25))[spot]
    trace[area] = (good & b["area"] & (width>=10.) & (colour<=-1.))[area]
    trace = np.stack([temporal_component(v) for v in trace])
    stable = np.array([sustained(v,7) for v in trace])
    old = (np.minimum(a["old_gap"].min(1),abs(a["error"]).min(1))>=9.)
    far = (gap<=5.) & (a["runner_up"]>=gap+2.5) & (a["old_gap"].min(1)-gap>=6.)
    verdict = np.full(len(trace),"weak_time","U24")
    for i in np.flatnonzero(stable):
        kind = family[i]
        if kind == "spot":
            verdict[i] = "finite_spot"
        elif kind == "area":
            verdict[i] = "blue_fill" if gap[i]<=5. and .04<a["alt_station"][i]<.96 else "uncertain_fill"
        elif kind == "house":
            verdict[i] = "ring_conflict" if far[i] else "ambiguous_ring"
        elif kind in ("line","blue","red","circle"):
            tint = np.median(b["tint"][i,trace[i]])
            contrary = (kind=="blue" and tint>.25) or (kind=="red" and tint<-.25)
            if not far[i] or not .015<a["alt_station"][i]<.985:
                verdict[i] = "ambiguous_path"
            elif contrary:
                verdict[i] = "wrong_tint"
            elif (extrapolate[i,H]>1.2 or b["count"][i,H]<9 or
                  np.median(b["old_rms"][i,trace[i]])<4.):
                verdict[i] = "weak_shape"
            else:
                verdict[i] = "carrier"
    verdict[~direct] = "weak_pixel"
    verdict[~old] = "small_gap"
    verdict[np.isin(family,["unknown","other"])] = "unknown"
    return dict(verdict=verdict,trace=trace,extrapolation=extrapolate,direct=direct,local=good)

def evaluate(a):
    z = profiles(a)
    b = measure(a,z)
    result = classify(a,z,b)
    for k,key in ((1,"minus"),(2,"plus")):
        result[key] = classify(a,z,b,k)["verdict"]
    return dict(result,**b,centre=z["centre"][:,:,0],width=z["width"][:,:,0],
                contrast=z["contrast"][:,:,0],colour=z["tint"][:,:,0],
                old_read=z["direct"][:,:,3],remote=z["centre"][:,:,START:])


def assess(shot,e,before,a):
    z = evaluate(a)
    require(np.array_equal(a["clock"],shot.c.pts) and np.array_equal(a["pts"],shot.c.pts[a["frame"]])
            and np.array_equal(a["row"],e["row"][a["index"]]),"mismatched profile inputs")
    k = a["ids"]
    eligible = (k>=0) & ~a["locked"] & (a["prior_action"]=="keep")
    require(np.array_equal(before["row"][k[eligible]],a["row"][eligible])
            and np.array_equal(before["original"][k[eligible]],a["uv"][eligible])
            and (before["scale"][k[eligible]]==1.).all(), "protected or previously changed input")
    positive = ("carrier","finite_spot","blue_fill","ring_conflict")
    null = np.isin(z["minus"],positive) | np.isin(z["plus"],positive)
    proposed = eligible & ~null
    line = proposed & (z["verdict"]=="carrier")
    soft = proposed & np.isin(z["verdict"],positive[1:])
    distance = occupied(dict(index=a["index"],frame=a["frame"]),e,shot,a["uv"],a["rival"],line)
    duplicate = line & (distance<6.)
    action = np.where(line,"replace",np.where(soft,"soft","keep"))
    change = {key:v.copy() for key,v in before.items()}
    ids = k[line]
    change["action"][ids] = "replace"
    change["reason"][ids] = np.where(duplicate[line],"stripe_duplicate","stripe")
    change["target"][ids] = a["rival"][line]
    change["station"][ids] = a["alt_station"][line]
    change["proposed"][ids] = a["uv"][line]
    change["duplicate_distance"][ids] = distance[line]
    change["disputed"][k[line|soft]] = True
    change["action"][k[soft]] = "soft"
    change["reason"][k[soft]] = z["verdict"][soft]
    change["scale"][k[soft|duplicate]] = .05
    for path,frame in np.unique(np.c_[a["rival"][line],a["frame"][line]],axis=0):
        take = k[line & (a["rival"]==path) & (a["frame"]==frame)]
        old = (e["path"]==path) & (e["frame"]==frame)
        left = max(1.,12.-np.sum(shot.weight[:shot.n][old]**2))
        load = np.sum((change["weight"][take]*change["scale"][take])**2)
        change["scale"][take] *= min(1.,np.sqrt(left/load))
    require(np.array_equal(before["uv"],change["uv"]) and
            np.array_equal(change["uv"][ids],a["uv"][line]) and (change["scale"]>0.).all(),"source pixel or weight")
    z.update(action=action,duplicate=duplicate,duplicate_gap=distance,null=null,eligible=eligible)
    return z,change
