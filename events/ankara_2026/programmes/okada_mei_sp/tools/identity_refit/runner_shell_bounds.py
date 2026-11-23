"""Use SAM2's source boot envelope as visible material, with explicit partner/leg/background rejection."""
import numpy as np
from runner_image_review import ROOT,OBS,read_json,write,digest

angles=np.arange(16)*2*np.pi/16
directions=np.stack([np.cos(angles),np.sin(angles)],axis=1)

def shell_vertices(packet):
    upper=packet['upper'];lower=packet['template']['vertices']
    def outer_ids(v):
        # Fixed support directions in the boot-local frame. Geometry is in native units.
        az=np.arange(20)*2*np.pi/20
        dirs=np.array([[np.cos(x)*np.cos(y),np.sin(x)*np.cos(y),np.sin(y)] for x in az for y in np.linspace(-np.pi/2,np.pi/2,9)])
        return np.unique((v@dirs.T).argmax(0))
    return upper[outer_ids(upper)],lower[outer_ids(lower)]

def source_envelopes():
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        pts=z['source_pts'];shots=z['shot_ids'];over=z['source_pair_overlap']
        reference=np.where(z['boundary_valid'][...,None],z['region'],np.nan);visible=z['visible']&(z['role']==1)
    chunks=[]
    from runner_boot_cache import BASE
    from pathlib import Path
    folder=Path(read_json(BASE/'active.json')['folder'])
    receipt=read_json(folder/'provenance.json')
    for a in range(0,len(pts),160):
        b=min(len(pts),a+160);file=folder/f'{a:05}_{b:05}.npz'
        if receipt['chunks'][file.name]!=digest(file):raise ValueError(('Original boot mask changed',file))
        with np.load(file) as z:
            np.testing.assert_array_equal(z['pts'],pts[a:b])
            chunks.append(tuple(z[k] for k in ('contour','quality','contrast','ambiguous')))
    outlines,qual,contrast,occ=[np.concatenate(v) for v in zip(*chunks)]
    n=len(pts);height=np.zeros((n,2,16));weights=np.zeros_like(height)
    centers=np.zeros((n,2,2));spans=np.zeros((n,2));allowed=np.zeros((n,2),bool)
    for i,f in zip(*np.where(qual[:,:,0]>0)):
        area,bw,bh,d,center_inside,_,light,chroma,overlap=qual[i,f]
        p=outlines[i,f];extent=max(bw,bh);span=np.array([bw,bh])
        if light<106 or chroma>min(49,.25*light+5) or np.count_nonzero(~occ[i,f])<9 or center_inside<-d*.3 or extent<12:continue
        if min(bw,bh)<.08*extent or area/(bw*bh)<.20:continue
        q=reference[i,f];q=q[np.isfinite(q).all(1)]
        # Two source observations can be partial, yet if their entire bounding boxes are
        # disjoint this is not a secure physical foot association.
        if visible[i,f] and len(q)>12:
            gap=np.maximum.reduce([np.zeros(2),q.min(0)-p.max(0),p.min(0)-q.max(0)])
            if np.linalg.norm(gap)>.1*extent+2:continue
        centers[i,f]=p.mean(0);spans[i,f]=extent;allowed[i,f]=True
        for k,u in enumerate(directions):
            proj=p@u
            ids=np.argsort(proj)[-4:];good=ids[~occ[i,f,ids]]
            if len(good)<2:continue
            signal=np.median(contrast[i,f,good]);w=np.clip(signal/22.,.12,1)
            height[i,f,k]=np.median(proj[good])
            weights[i,f,k]=w*(1.-.70*overlap)
    for i,f in zip(*np.where(allowed)):
        adj=[j for j in (i-1,i+1) if 0<=j<n and shots[j]==shots[i] and allowed[j,f] and
            np.linalg.norm(centers[j,f]-centers[i,f])<max(22.,.78*spans[i,f]) and .58<spans[i,f]/spans[j,f]<1.7]
        if not len(adj):weights[i,f]*=.22
    np.savez_compressed(ROOT/'original_boot_envelopes.npz',pts=pts,height=height,weight=weights,centers=centers,span=spans,
        contour=outlines,usable_points=(~occ)&(contrast>=3)&(weights.max(2)>0)[:,:,None],quality=qual)
    print('source boot silhouettes',int((weights.max(2)>0).sum()),'missing historic outline with visible new boot',int(((weights.max(2)>0)&~visible).sum()),flush=True)

def shell_rows(uv,world,observed,w,upper_count,camera,jac):
    # Compare support planes of the photographed shoe with the interval between the actual
    # boot upper and the complete assembly. A mask ending at the outsole does not force
    # steel into the outsole. Other views can resolve the steel directly.
    d=directions
    h=uv@d.T
    up=h[:,:upper_count];iu=up.argmax(1);iall=h.argmax(1)
    ii=np.arange(len(h))[:,None];k=np.arange(len(d))[None]
    inner=up[ii,iu,k];outer=h[ii,iall,k]
    # A 2-pixel band accounts for subpixel rasterization and exclusion of isolated mask spurs.
    low=np.minimum(inner,outer)-1.7;high=np.maximum(inner,outer)+1.7
    below=observed<low
    resid=np.where(below,observed-low,np.maximum(0,observed-high))
    idx=np.where(below,iu,iall);p=world[ii,idx]
    matrix=np.einsum('kd,nkde->nke',d,camera(p)@jac(p))
    # Low contrast or uncertain association has bounded influence. Dense isolated mistakes
    # never get the strength of a sharp, original steel segment.
    weight=w*1.8/(1+(resid/15.)**2)
    weight=np.where(abs(resid)>45,weight*.08,weight)
    return matrix,resid,weight

if __name__=='__main__':source_envelopes()
