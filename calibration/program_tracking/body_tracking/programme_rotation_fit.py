"""Estimate source-timed turn phase and recover articulated depth from adjacent rotating views."""
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d,median_filter
from scipy.spatial.transform import Rotation
from .programme_world_ik import basis,unit


def rotz(angle):
    angle=np.asarray(angle)
    return Rotation.from_rotvec(np.stack([np.zeros_like(angle),np.zeros_like(angle),angle],axis=-1)).as_matrix()


def phase(times,obs,prior,projection,kind):
    # Signed shoulder and hip widths vary approximately sinusoidally as the skater turns.
    m=len(times);bins=200;angles=np.arange(bins)*2*np.pi/bins
    view=np.arctan2(projection[:,0,1],projection[:,0,0])
    widths=np.stack([obs[:,5,0]-obs[:,6,0],obs[:,11,0]-obs[:,12,0]],-1)
    weights=np.stack([obs[:,5:7,2].min(1),obs[:,11:13,2].min(1)],-1)
    widths=np.nan_to_num(widths);weights=np.nan_to_num(weights).clip(0,1)
    # Local scale follows zoom and pose, robust to side-on exposures.
    from scipy.ndimage import percentile_filter
    amplitude=percentile_filter(abs(widths),88,size=(25 if kind=='jump' else 41,1),mode='nearest').clip(8)
    ratio=(widths/amplitude).clip(-1.25,1.25)
    pred=np.cos(angles[None,:]-view[:,None])
    measure=(np.minimum(abs(pred[:,:,None]-ratio[:,None]),.95)*weights[:,None]).sum(-1)
    measure+=.13*(1-np.cos(angles-prior[:,None]))
    # Estimate the local period from recurrences of full-body source landmarks.
    centered=obs[:,:17,:2]-obs[:,11:13,:2].mean(1)[:,None]
    norm=np.maximum(amplitude[:,0],25)[:,None,None]
    features=np.nan_to_num((centered/norm).clip(-7,7))
    conf=np.nan_to_num(obs[:,:17,2]).clip(0,1)
    lags=np.arange(6 if kind=='jump' else 11,22 if kind=='jump' else 49)
    costs=[]
    for lag in lags:
        left=np.clip(np.arange(m)-lag//2,0,m-1);right=np.clip(left+lag,0,m-1)
        w=conf[left]*conf[right]
        diff=np.linalg.norm(features[right]-features[left],axis=-1)
        difference=(np.minimum(diff,3)*w).sum(1)/w.sum(1).clip(1)
        costs.append(gaussian_filter1d(difference,4 if kind=='jump' else 7)+.0017*lag)
    cost=np.array(costs)
    period=lags[cost.argmin(0)]
    hz=50/median_filter(period.astype(float),size=7,mode='nearest')
    increments=np.arange(0,34 if kind=='jump' else 26)
    index=(np.arange(bins)[:,None]-increments[None])%bins
    dv=np.arange(-5,6)
    previous=increments[:,None]+dv[None]
    legal=(previous>=0)&(previous<len(increments))
    previous=previous.clip(0,len(increments)-1)
    back=[];score=np.broadcast_to((-measure[0]-.25*(1-np.cos(angles-prior[0])))[:,None],(bins,len(increments))).copy()
    for i in range(1,m):
        centre=bins*.02*hz[i]
        transition=score[index[:,:,None],previous[None]]-.022*dv**2
        transition=np.where(legal[None],transition,-np.inf)
        best=transition.argmax(2)
        back.append(np.take_along_axis(np.broadcast_to(previous,transition.shape),best[:,:,None],axis=2)[:,:,0].astype(np.uint8))
        score=transition.max(2)-2.8*measure[i,:,None]-.00055*(increments-centre)**2
    k,v=np.unravel_index(np.argmax(score-.35*(1-np.cos(angles-prior[-1]))[:,None]),score.shape);path=[k]
    for last in reversed(back):
        v0=int(last[k,v]);k=(k-increments[v])%bins;v=v0;path.append(k)
    return gaussian_filter1d(np.unwrap(angles[path[::-1]]),.85,mode='nearest')


def posture_phase(times,theta,observed,episodes):
    from scipy.sparse import diags,eye
    from scipy.sparse.linalg import spsolve
    result=theta.copy()
    for e in episodes:
        a,b=e['range'];use=np.flatnonzero((times>=a)&(times<=b));m=len(use)
        if m<14:continue
        o=observed[use];initial=theta[use]
        # Use both axes of the head, elbows and free leg relative to the hips.
        # Shoulder width alone loses phase for several exposures of a bent-over spin.
        side=1 if e['support']=='left' else 0
        pivot=np.nanmean(o[:,11:13,:2],axis=1)
        marks=o[:,[0,5,6,7,8,9,10,13+side,15+side]].copy()
        y=np.nan_to_num(marks[:,:,:2]-pivot[:,None])
        scale=np.maximum(70,np.percentile(abs(y).max(2),90,axis=0));y=y/scale[None,:,None]
        conf=np.nan_to_num(marks[:,:,2]).clip(0,1)
        conf*=np.array([1.6,.65,.65,.72,.72,.48,.48,1.0,1.1])
        feet=np.linalg.norm(o[:,15,:2]-o[:,16,:2],axis=-1)
        conf[:,-1]*=np.nan_to_num(np.clip(feet/65,0,1))
        angle=gaussian_filter1d(initial,2.7,mode='nearest')
        smooth=diags([1.,-2.,1.],[0,1,2],shape=(m-2,m),format='csr')
        curve=145*(smooth.T@smooth);robust=np.ones_like(conf)
        for _ in range(14):
            tones=np.stack((np.ones(m),np.cos(angle),np.sin(angle)),1)
            w=conf*robust
            h=np.einsum('ni,nj,nk->nkij',tones,tones,w)
            rhs=np.einsum('ni,nkc,nk->nkic',tones,y,w)
            h=gaussian_filter1d(h,17,axis=0,mode='nearest')+.018*np.eye(3)
            rhs=gaussian_filter1d(rhs,17,axis=0,mode='nearest')
            coeff=np.linalg.solve(h,rhs)
            model=np.einsum('ni,nkic->nkc',tones,coeff)
            grad=-np.sin(angle)[:,None,None]*coeff[:,:,1]+np.cos(angle)[:,None,None]*coeff[:,:,2]
            diff=y-model;robust=1/np.maximum(1,np.linalg.norm(diff,axis=2)/.19)
            diag=(w[:,:,None]*grad**2).sum((1,2))
            target=(w[:,:,None]*grad*diff).sum((1,2))+.025*(initial-angle)-curve@angle
            correction=spsolve(diags(diag+.025)+curve,target)
            angle+=np.clip(correction,-.20,.20)
        blend=np.clip(np.minimum(times[use]-a,b-times[use])/.17,0,1)
        result[use]+=blend*(angle-initial)
    return result


def rotating_targets(stamps,p,world,whole,cam,scale,events,*,fixed_sides=False,holds=None):
    # Keypoint bundle includes distal foot landmarks to initialise rigid skate attitude.
    n=len(stamps)
    mask=np.zeros(n);phase_all=np.full(n,np.nan);smooth=world.copy()
    for event in events:
        a,b=event['range'];ix=np.flatnonzero((stamps>=a)&(stamps<=b))
        if len(ix)<8:continue
        m=len(ix);o=whole[ix].copy();x=world[ix];pos=p[ix]
        uv,J=cam.with_jacobian(np.concatenate([pos[:,None],x],1)/scale,ix)
        J/=scale
        # World shoulder line sets phase origin. Rotating reconstruction does not prescribe a 3D pose.
        axis=x[:,0]-x[:,1]
        yaw=np.arctan2(axis[:,1],axis[:,0])
        th=phase(stamps[ix],o,yaw,J[:,0],event['kind'])
        if event.get('heading_readings'):
            # A visible chest/back pair distinguishes complete turns even
            # when the monocular pose prior reverses direction mid-flight.
            readings=np.asarray(event['heading_readings'],float)
            local_times=stamps[ix]
            if (readings.shape[1] != 2 or np.any(np.diff(readings[:,0]) <= 0)
                    or not np.all(np.isin(np.rint(readings[:,0]*12800).astype(int),
                                           np.rint(local_times*12800).astype(int)))):
                raise ValueError('Heading readings must refer to ordered original exposures')
            at=np.searchsorted(local_times,readings[:,0])
            view=np.unwrap(np.arctan2(J[:,0,0,1],J[:,0,0,0]))
            heading=view[at]+np.pi*readings[:,1]
            th=np.unwrap(th)
            # Keep the measured winding number through all marked crossings.
            corrected=np.interp(local_times,readings[:,0],heading)
            for outside,end in ((local_times<readings[0,0],0),(local_times>readings[-1,0],-1)):
                corrected[outside]=heading[end]+th[outside]-th[at[end]]
            th=corrected
        if holds and event['kind']=='spin':
            th=posture_phase(stamps[ix],th,o,holds)
        R=rotz(th)
        # A whole leg retains its identity when the 2D detector flips both sides mid-spin.
        if event['kind']=='spin' and not fixed_sides:
            delta=o[:,15,1]-o[:,16,1]
            signed=median_filter(np.nan_to_num(delta),25,mode='nearest')
            swap=(delta*signed<0)&(abs(signed)>40)&(abs(delta)>40)
            for l,r in [(13,14),(15,16),(17,20),(18,21),(19,22)]:
                o[swap,l],o[swap,r]=o[swap,r].copy(),o[swap,l].copy()
            whole[ix]=o
        feet=o[:,17:23].reshape(m,2,3,3)
        toeheel=np.stack((feet[:,:,:2].mean(2),feet[:,:,2]),axis=2).reshape(m,4,3)
        evidence=np.concatenate((o[:,5:17],toeheel),1);conf=np.nan_to_num(evidence[:,:,2]).clip(0,1)
        conf*=((evidence[:,:,1]>4)&(evidence[:,:,1]<1076)&(evidence[:,:,0]>4)&(evidence[:,:,0]<1916))
        design=J[:,1:]@R[:,None];relative=np.einsum('nji,nkj->nki',R,x-pos[:,None])
        intercept=uv[:,1:]-(design@relative[:,:,:,None]).squeeze(-1)
        desired=np.nan_to_num(evidence[:,:,:2])-intercept
        sigma=3.4 if event['kind']=='jump' else 5.2
        robust=np.ones_like(conf)
        prior_w=.006*(np.linalg.norm(design,axis=(-2,-1))**2)
        for _ in range(4):
            w=(conf**3)*robust
            h=np.einsum('nkij,nkil,nk->nkjl',design,design,w)
            rhs=np.einsum('nkij,nki,nk->nkj',design,desired,w)
            h=gaussian_filter1d(h,sigma,axis=0,mode='nearest')+prior_w[:,:,None,None]*np.eye(3)
            rhs=gaussian_filter1d(rhs,sigma,axis=0,mode='nearest')+prior_w[:,:,None]*gaussian_filter1d(relative,sigma,axis=0,mode='nearest')
            fitted=np.linalg.solve(h,rhs[:,:,:,None]).squeeze(-1)
            residual=np.linalg.norm((design@fitted[:,:,:,None]).squeeze(-1)-desired,axis=-1)
            robust=np.minimum(1,18/np.maximum(residual,1.e-6))
        result=pos[:,None]+np.einsum('nij,nkj->nki',R,fitted)
        ramp=np.minimum(np.arange(m),np.arange(m)[::-1])
        blend=np.minimum(1,ramp/(4 if event['kind']=='jump' else 7))
        smooth[ix]+=blend[:,None,None]*(result-x);mask[ix]=blend;phase_all[ix]=th
    return smooth,mask,phase_all
