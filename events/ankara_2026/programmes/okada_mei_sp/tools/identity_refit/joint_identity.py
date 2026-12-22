"""Associate temporally unordered detector legs with independently tracked boot material."""
import numpy as np
from scipy.special import logsumexp

def resolve(uv,valid,region,boundary,shots,available):
    """Second-order two-assignment smoother. No transition or image measurement crosses a cut."""
    n=len(uv);legs=np.where(valid[:,13:17,None],uv[:,13:17],np.nan).reshape(n,2,2,2)
    visible=boundary&available[:,None,None]
    lo=np.where(visible[...,None],region,np.inf).min(2);hi=np.where(visible[...,None],region,-np.inf).max(2)
    present=visible.sum(2)>=8
    lo=np.where(present[...,None],lo,0);hi=np.where(present[...,None],hi,0)
    # Boot length and the image-space distance from ankle centre to cuff vary with the view.
    span=np.maximum(hi-lo,1);bottom=hi.copy();bottom[:,:,1]-=.08*span[:,:,1]
    top=lo-np.stack((.18*span[:,:,0],.55*span[:,:,1]),-1);bottom[:,:,0]+=.18*span[:,:,0]
    fit=np.zeros((n,2));fit[:,1]=1.
    for j in range(2):
        point=legs[:,1,::1 if j==0 else -1];off=np.maximum(top-point,0)+np.maximum(point-bottom,0)
        d=np.linalg.norm(off/np.maximum(5,.14*span),axis=-1)
        use=present&np.isfinite(d);fit[:,j]+=np.where(use,np.minimum(d,15),0).sum(1)*1.5
    fit[~available]=0.
    # State (a,b) is the assignment at the preceding and current exposure.
    pairs=np.array([[0,0],[0,1],[1,0],[1,1]]);cost=np.full((n,4,4),np.inf)
    moves=np.stack((legs,legs[:,:,::-1]),1)
    for i,(a,b) in enumerate(pairs):
        for j,(k,c) in enumerate(pairs):
            if b!=k:continue
            diff=moves[2:,c]-2*moves[1:-1,b]+moves[:-2,a]
            magnitude=np.linalg.norm(diff,axis=-1)
            cost[2:,i,j]=np.nansum(np.minimum(magnitude/7,13),axis=(1,2))*.55+.65*(b!=c)+fit[2:,c]
    logp=np.zeros((n,2))
    for shot in np.unique(shots):
        ix=np.flatnonzero(shots==shot);groups=np.split(ix,np.where(np.diff(ix)!=1)[0]+1)
        for g in groups:
            if len(g)<3:logp[g]=-fit[g];continue
            lo_idx,hi_idx=g[0],g[-1]+1
            f=np.zeros((len(g),4));beta=np.zeros_like(f)
            f[1]=-fit[g[0],pairs[:,0]]-fit[g[1],pairs[:,1]]-.65*(pairs[:,0]!=pairs[:,1])
            for t in range(2,len(g)):
                f[t]=logsumexp(f[t-1,:,None]-cost[g[t]],axis=0);f[t]-=f[t].max()
            for t in range(len(g)-2,0,-1):
                beta[t]=logsumexp(beta[t+1,None,:]-cost[g[t+1]],axis=1);beta[t]-=beta[t].max()
            weights=f+beta
            for a in range(2):
                logp[lo_idx+1:hi_idx,a]=logsumexp(weights[1:,pairs[:,1]==a],axis=1)
                logp[lo_idx,a]=logsumexp(weights[1,pairs[:,0]==a])
    logp-=logsumexp(logp,axis=1,keepdims=True)
    return np.exp(logp)

