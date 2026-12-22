"""Locate a rigid outsole, mounting posts and runner assembly in original broadcast pixels."""
import cv2,numpy as np,time
from runner_image_review import ROOT,WORK,OBS,OLD,read_json,write,digest
from fit_transitions import bind,prepared
from motion_overlay import moving_projection
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from calibration.program_tracking.body_tracking.skate_template import _sole_half_width,_sole_bottom
from rinkspace.viewer3d.source import SourceVideo

def local_geometry(binding):
    packet=binding.packet();p=packet['parameters'];e=packet['edges'].mean(0)[::5]
    x=np.linspace(.02,.98,len(e))*p.sole_length_m
    half=_sole_half_width(x,p);z=_sole_bottom(x,p)
    geo=[e,e+[0,0,p.blade_web_height_m],np.c_[x,-half,z],np.c_[x,half,z]]
    v=np.asarray(packet['template']['vertices'])
    faces=packet['template']['faces'];parts=packet['template']['face_parts']
    for part in ('rear_post','front_post'):
        points=v[np.unique(faces[np.array(parts)==part])]
        lo=points.min(0);hi=points.max(0)
        z=np.linspace(lo[2],hi[2],len(e))
        for x0 in [lo[0],hi[0]]:
            geo.append(np.c_[np.full(len(e),x0),np.zeros(len(e)),z])
    return np.asarray(geo)
def project(parent):
    path=ROOT/('mount_pixels_'+parent.name+'.npz');key=digest(parent/'candidate.npz')
    if path.exists():
        with np.load(path) as z:
            if str(z['parent'])==key:return z['uv']
    ref,cam,*_=bind(prepared,parent/'source.json',parent/'candidate.npz')
    loc=local_geometry(ref.binding);flat=loc.reshape(-1,3)
    result=[]
    for a in range(0,len(ref.times),44):
        ii=np.arange(a,min(len(ref.times),a+44))
        tt=(ref.times[ii,None]+cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)).ravel()
        fk=fk_state(ref,ref.at(tt),np.zeros((len(tt),69)))
        points=fk['O'][:,:,None]+np.einsum('nfij,pj->nfpi',fk['R'],flat)
        uv=moving_projection(cam,points.reshape(len(ii),5,-1,3),ii)['uv']
        result.append(uv.reshape(len(ii),2,*loc.shape[:2],2).astype('f4'))
    uv=np.concatenate(result);np.savez_compressed(path,parent=key,uv=uv)
    return uv

def unit(a):
    return a/np.maximum(.0001,np.linalg.norm(a,axis=-1,keepdims=True))
def pixels(arr,p):
    loc=np.rint(p).astype(int)
    return arr[np.clip(loc[...,1],0,arr.shape[0]-1),np.clip(loc[...,0],0,arr.shape[1]-1)]
def fit_image(rgb,geometry,contour,contour_ok,broad=False):
    g=geometry.copy()
    anchor=g[0].mean(0)
    if not np.isfinite(g).all() or np.any(anchor<[-250,-250]) or np.any(anchor>[2170,1330]):return
    span=np.linalg.norm(g[0,0]-g[0,-1])
    if span<9:return
    margin=int(np.clip(span*.8,26,150))
    lo=np.maximum([0,0],np.floor(g.min((0,1))-margin)).astype(int)
    hi=np.minimum([rgb.shape[1],rgb.shape[0]],np.ceil(g.max((0,1))+margin)).astype(int)
    if (hi-lo).min()<9:return
    image=rgb[lo[1]:hi[1],lo[0]:hi[0]].astype('f4')
    g-=lo;anchor-=lo;blur=cv2.GaussianBlur(image,(3,3),.68)
    gx=cv2.Sobel(blur,-1,1,0,ksize=3,scale=.125);gy=cv2.Sobel(blur,-1,0,1,ksize=3,scale=.125)
    do=unit(g[0].mean(0)-g[2:4].mean((0,1)));side=unit(g[0,-1]-g[0,0])
    sep=abs(np.cross(side,g[0].mean(0)-g[2:4].mean((0,1))))
    if sep<2:return
    # The exterior sole edge is normally the side farther towards the rail.
    pick=2+int((g[3].mean(0)-g[2].mean(0))@do>0)
    lines=g[[0,1,pick,4,5,6,7]][:,::2]
    tang=unit(np.gradient(lines,axis=1));norm=tang[...,::-1]*[-1.,1.]
    norm[0]*=np.where((norm[0]*do).sum(-1,keepdims=True)>=0,1.,-1.)
    # Compare the sole, both posts and the lower and upper edge of the SAME runner.
    # Search a single similarity transform for the complete assembly.
    along=np.linspace(-1,1,5)*min(32,max(6,span*.23))
    across=np.linspace(-1,1,9)*min(32,max(6,span*.24))
    def solve(center,dt,dn,angles,scales):
        aa,bb,theta,scale=np.meshgrid(dt,dn,np.deg2rad(angles),scales,indexing='ij')
        versions=np.c_[aa.ravel(),bb.ravel(),theta.ravel(),scale.ravel()]
        dx,dy,th,sc=versions.T
        rotate=np.stack([np.cos(th),-np.sin(th),np.sin(th),np.cos(th)],axis=1).reshape(-1,2,2)
        offsets=center+dx[:,None]*side+dy[:,None]*np.array([-side[1],side[0]])
        coords=np.einsum('cij,klj->ckli',rotate,lines-anchor)*sc[:,None,None,None]+offsets[:,None,None]
        normal=np.einsum('cij,klj->ckli',rotate,norm)
        dot=pixels(gx,coords)*normal[...,0]+pixels(gy,coords)*normal[...,1]
        material=np.minimum(np.abs(dot),45.)
        # Dark rail with brighter ice outside is the common case; steel reflections reverse polarity.
        # Both signs remain eligible and require agreement with the other connected material boundaries.
        steel=material[:,0].mean(1)*.72+np.maximum(0,np.minimum(dot[:,0],42)).mean(1)*.28
        upper=material[:,1].mean(1)
        sole=material[:,2].mean(1)
        posts=np.maximum(material[:,3],material[:,4]).mean(1)+np.maximum(material[:,5],material[:,6]).mean(1)
        # Evidence that the proposed lower band is a material edge supported along its length.
        strength=(material[:,0]>2).mean(1)
        cost=steel*.50+upper*.15+sole*.28+posts*.145
        # A line on the outsole must leave enough room to fit the observed mount and boot.
        cost+=np.minimum(steel,np.minimum(sole,posts*.60))*.36
        if contour_ok:
            # Source silhouette is only a weak supporting cue because a toe can be occluded.
            d=np.linalg.norm(coords[:,0,::4,None,:]-(contour[None,None]-lo),axis=-1).min(-1)
            cost-=.30*np.minimum(16,d).mean(1)
        cost-=.07*np.linalg.norm(offsets-anchor,axis=1)+.60*np.abs(np.log(sc))
        best=cost.argmax()
        return offsets[best],th[best],sc[best],cost[best],np.array([steel[best],upper[best],sole[best],posts[best],strength[best]]),coords[best]
    angles=[-65.,-45.,-28.,-14.,0.,14.,28.,45.,65.] if broad else [-15.,0.,15.]
    off,theta,scale,*_=solve(anchor,along,across,angles,[1.])
    delta=min(4,max(1.,span*.035))
    off,theta,scale,value,strength,geom=solve(off,np.array([-delta,0,delta]),np.linspace(-2,2,7)*delta/2,np.rad2deg(theta)+np.array([-6.,0.,6.]),[.94,1.,1.06])
    return (geom[0]+lo).astype('f4'),strength,np.array([*(off-anchor),theta,scale,value]),geom[2]+lo

def run():
    cv2.setNumThreads(1)
    parent=WORK/'runner_delivery';uv=project(parent)
    cfg=read_json(ROOT/'image_method.json');reader=SourceVideo(cfg['source'],(1,12800))
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        pts=z['source_pts'];p=z['region'];visible=z['visible']&(z['role']==1);valid=z['boundary_valid'];over=z['source_pair_overlap']
    n=len(pts);out=np.full((n,2,9,2),np.nan,'f4');sole=out.copy();stats=np.zeros((n,2,5),'f4');motion=stats.copy()
    with np.load(WORK/'runner_delivery/material_choice.npz') as z:hold=z['withheld']
    for i,stamp in enumerate(pts):
        im=cv2.cvtColor(reader.read(int(stamp)),cv2.COLOR_RGB2GRAY)
        for f in range(2):
            poly=p[i,f][valid[i,f]&np.isfinite(p[i,f]).all(1)]
            res=fit_image(im,uv[i,f],poly[::3],visible[i,f] and len(poly)>7)
            if res is not None:out[i,f],stats[i,f],motion[i,f],sole[i,f]=res
        if i%1000==0:print('complete mount search',i,flush=True)
    reader.close()
    use=(stats[:,:,0]>3.0)&(stats[:,:,2]>3.)&(stats[:,:,3]>6.)&(stats[:,:,4]>=.55)&(over[:,None]<.16)
    use &=visible
    np.savez_compressed(ROOT/'mount_observations.npz',pts=pts,runner=out,sole=sole,quality=stats,transform=motion,use=use,
        hold=hold,parent=digest(parent/'candidate.npz'),source_sha256=cfg['source_sha256'])
    print('material matched',use.sum(),flush=True)
if __name__=='__main__':run()
