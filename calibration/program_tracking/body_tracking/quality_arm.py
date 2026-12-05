"""Evidence-conditioned two-link upper-limb proposals on a registered source clock.

Operate on the shoulder and elbow local rotations only. The shot metadata, source
measurements and semantic guards are explicit runtime inputs, not anatomical truth.
"""
from __future__ import annotations

import numpy as np


def reserved_mask(pts, shots, windows):
    pts, shots = np.asarray(pts), np.asarray(shots)
    if pts.dtype.kind not in 'iu' or np.any(np.diff(pts) <= 0) or pts.shape != shots.shape:
        raise ValueError('Invalid source/shot clock')
    mask = np.zeros(len(pts), bool)
    for w in windows:
        lo, hi = w['protect_first_pts'], w['protect_last_pts']
        if type(lo) is not int or type(hi) is not int or lo > hi:
            raise ValueError('Invalid protected PTS interval')
        a, b = np.searchsorted(pts, [lo, hi]); shot = w['shot']
        if b >= len(pts) or pts[a] != lo or pts[b] != hi or not np.all(shots[a:b+1] == shot):
            raise ValueError('Protection interval must identify recorded exposures in one shot')
        mask[a:b+1] = True
    return mask


def _arm_jacobian(chain, rotations, image_jac):
    """Jacobian of the two projected sites w.r.t. local right-multiplied rotations."""
    joints = np.asarray(chain)
    n = len(joints)
    world = np.zeros((n,2,3,6))
    for site in (0,1):
        for bone in range(site+1):
            # Each row before transposing back is a world angular axis crossed with its lever.
            world[:,site,:,3*bone:3*bone+3] = np.cross(
                rotations[:,bone].swapaxes(1,2), (joints[:,site+1]-joints[:,bone])[:,None]).swapaxes(1,2)
    return image_jac @ world


def source_sites(uv, whole, raw, side, excluded, image_wh=(1920,1080)):
    """Admit ipsilateral elbow/wrist sites from two reassociated source heads.

    Confidence values are the recorded detector scores (not probabilities for
    whole). A hand-root reading can veto a wrist; no inferred occluded position
    becomes an observation. A view-adaptive separation check rejects crossed or
    collapsed sides rather than reassigning them to fit the warm start.
    """
    s = side; opposite = 1-s
    whole = np.asarray(whole,float).copy(); raw = np.asarray(raw,float).copy()
    whole[excluded] = np.nan; raw[excluded] = np.nan
    ids = np.array([7+s,9+s]); bone = np.array([18+s,20+s])
    a,b = whole[:,ids],raw[:,ids]
    norm = lambda x: np.linalg.norm(x,axis=-1)
    scale = np.clip(norm(uv[:,18+s]-uv[:,16+s])+norm(uv[:,20+s]-uv[:,18+s]),70,380)[:,None]
    disagreement = norm(a[...,:2]-b[...,:2]); max_disagreement = 5. + .048*scale
    target = .55*a[...,:2]+.45*b[...,:2]
    other = whole[:,[7+opposite,9+opposite],:2]
    own_dist = norm(target-uv[:,bone]); opposite_dist = norm(target-uv[:,[18+opposite,20+opposite]])
    good = ((a[...,2]>2.15) & (b[...,2]>.76) & np.isfinite(target).all(-1)
            & (target > [5,5]).all(-1) & (target < np.asarray(image_wh)-6).all(-1)
            & (disagreement<max_disagreement) & (own_dist<18+.24*scale)
            & (own_dist+3 < opposite_dist) & (norm(target-other)>7+.045*scale))
    # The primary shoulder should not be attached to the other person's box/limb.
    shoulder = whole[:,5+s]; shoulder_b = raw[:,5+s]
    good &= ((shoulder[:,2]>2.) & (shoulder_b[:,2]>.75)
             & (norm(shoulder[:,:2]-shoulder_b[:,:2]) < 10+.07*scale[:,0])
             & (norm(shoulder[:,:2]-uv[:,16+s])<18+.22*scale[:,0]))[:,None]
    hand = whole[:,91+21*s]; high = hand[:,2]>1.7
    good[:,1] &= ~high | (norm(hand[:,:2]-target[:,1])<7+.055*scale[:,0])
    # At a rapid identity change one frame can fool both networks; require support
    # on nearby exposures of this very shot. Excluded pixels were removed above.
    from scipy.ndimage import convolve1d
    good &= convolve1d(good.astype(float),np.ones(5),axis=0,mode='constant')>=3
    weight = good*(np.clip((a[...,2]-1.8)/1.7,.2,1)*np.clip((b[...,2]-.70)/.22,.2,1)
                  /(1+(disagreement/(.7*max_disagreement))**2))
    weight[:,1] *= 1.2
    return np.nan_to_num(target), np.nan_to_num(weight), np.nan_to_num(disagreement)


def two_link_step(chain, rotations, image_jac, residual, weight, lock):
    """One bounded, shot-local joint proposal. Regularize *corrections*, never filmed motion.

    The two elbow/wrist pixel residuals determine the RHS. All evidence removed means
    exactly zero correction, irrespective of how jerky the parent's motion is. A
    locked rotation is eliminated entirely, not attracted to a pseudo observation.
    """
    from scipy.sparse import bsr_matrix, eye, kron
    from scipy.sparse.linalg import spsolve
    n = len(chain)
    J = _arm_jacobian(chain, rotations, image_jac)
    w = np.where(lock[:,None], 0., weight) / 5.**2
    b = np.einsum('nsck,nsc,ns->nk',J,residual,w)
    H = np.einsum('nsck,nscl,ns->nkl',J,J,w)
    # Penalize axial twist and out-of-plane elbow motion more than small flexion.
    normal = np.cross(chain[:,1]-chain[:,0],chain[:,2]-chain[:,1])
    normal /= np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1.e-8)
    axis = (rotations[:,1].swapaxes(1,2) @ normal[...,None])[...,0]
    H[:,:3,:3] += np.eye(3)/.15**2
    H[:,3:,3:] += np.eye(3)/.09**2 + (1/.17**2-1/.09**2)*axis[:,:,None]*axis[:,None,:]
    at = np.arange(n)
    matrix = bsr_matrix((H,at,np.r_[at,n]),shape=(6*n,6*n)).tocsr()
    identity = eye(n).tocsr()
    d1 = identity[1:] - identity[:-1]
    d2 = d1[1:] - d1[:-1]
    matrix += kron(d1.T@d1/.046**2 + d2.T@d2/.024**2,eye(6),format='csr')
    active = np.repeat(~np.asarray(lock,bool),6); x = np.zeros(6*n)
    sub = matrix[active][:,active]
    if np.any(b) and np.any(active):
        x[active] = spsolve(sub,b.ravel()[active])
    if not np.isfinite(x).all(): raise ValueError('Non-finite arm proposal')
    x = x.reshape(n,2,3)
    # Continuous saturation, at 10 degrees per local bone, prior to exact FK review.
    radius = np.linalg.norm(x,axis=2,keepdims=True); limit = np.deg2rad(10.)
    x *= np.tanh(radius/limit)*limit/np.maximum(radius,1e-15)
    after = np.einsum('nsck,nk->nsc',J,x.reshape(n,6))-residual
    return x, dict(active_scalars=int(active.sum()), nnz=int(sub.nnz), source_marks=int((w>0).sum()),
                   linearized_weighted_before=float(np.sum(w*np.sum(residual**2,axis=-1))),
                   linearized_weighted_after=float(np.sum(w*np.sum(after**2,axis=-1))),
                   limit_deg=10.,solver='direct sparse conditional two-link proposal; not camera/scene LM')
