"""Search the rigid boot mounting across a wider angular range and compare with the narrower fit."""
import cv2,numpy as np
from concurrent.futures import ProcessPoolExecutor
from runner_mount_image import ROOT,WORK,OBS,project,fit_image,SourceVideo,read_json,digest

def segment(params):
    a,b=params
    file=ROOT/f'wide_{a}_{b}.npz';key=digest(WORK/'mounted_delivery/candidate.npz')
    if file.exists():
        with np.load(file) as z:
            if str(z['key'])==key:return file
    cv2.setNumThreads(1)
    r=SourceVideo(read_json(ROOT/'image_method.json')['source'],(1,12800))
    with np.load(ROOT/'mount_pixels_mounted_delivery.npz') as z:geo=z['uv'][a:b]
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        pts=z['source_pts'][a:b];p=z['region'][a:b];visible=(z['visible']&(z['role']==1))[a:b];valid=z['boundary_valid'][a:b];over=z['source_pair_overlap'][a:b]
    shape=(len(pts),2,9,2);rail=np.full(shape,np.nan,'f4');sole=rail.copy();quality=np.zeros((len(pts),2,5),'f4');transform=quality.copy()
    for i,stamp in enumerate(pts):
        im=cv2.cvtColor(r.read(int(stamp)),cv2.COLOR_RGB2GRAY)
        for f in range(2):
            if not visible[i,f] or over[i]>.16:continue
            ptsf=p[i,f][valid[i,f]&np.isfinite(p[i,f]).all(1)]
            hit=fit_image(im,geo[i,f],ptsf[::3],len(ptsf)>=8,broad=True)
            if hit is not None:rail[i,f],quality[i,f],transform[i,f],sole[i,f]=hit
    r.close();np.savez_compressed(file,key=key,rail=rail,sole=sole,quality=quality,transform=transform)
    return file
def run():
    p=WORK/'mounted_delivery';n=len(project(p))
    chunks=[(a,min(n,a+600)) for a in range(0,n,600)]
    with ProcessPoolExecutor(max_workers=4) as ex:paths=list(ex.map(segment,chunks))
    groups=[]
    for path in paths:
        with np.load(path) as z:groups.append({k:z[k] for k in ('rail','sole','quality','transform')})
    arr={k:np.concatenate([g[k] for g in groups]) for k in groups[0]};q=arr['quality'];tr=arr['transform']
    pass1=(q[:,:,0]>3)&(q[:,:,2]>3)&(q[:,:,3]>6)&(q[:,:,4]>=.55)
    # Large changes require locally coherent orientation across successive exposures of the same shot.
    with np.load(OBS/'shoe_occlusion_source.npz') as z:shot=z['shot_ids'];pts=z['source_pts']
    u=arr['rail'][:,:,-1]-arr['rail'][:,:,0];u/=np.maximum(.1,np.linalg.norm(u,axis=-1,keepdims=True))
    same=(u[1:]*u[:-1]).sum(-1)>.92
    pair=same&pass1[1:]&pass1[:-1]&(shot[1:]==shot[:-1])[:,None]
    adjacent=np.zeros_like(pass1);adjacent[:-1]|=pair;adjacent[1:]|=pair
    use=pass1&(adjacent|(abs(tr[:,:,2])<.22))
    np.savez_compressed(ROOT/'wide_fit.npz',pts=pts,use=use,**arr)
    print('source structural observations',int(use.sum()),'large rotations',int((use&(abs(tr[:,:,2])>.40)).sum()),flush=True)
if __name__=='__main__':run()
