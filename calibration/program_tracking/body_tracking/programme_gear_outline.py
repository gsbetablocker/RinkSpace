"""Fit the rigid boot sides, toe and steel against the same native exposures."""
import json
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import diags,eye,kron
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .action_clip_input import _official_frames,_sha256
from .programme_seed import log,write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,evaluate_fk,make_quat,quat_matrices
from .programme_world_player import equipment
from .programme_rail_refinement import differential,end_pose,block_matrix
from .programme_transport_stability import repair
from .programme_world_stability import glide


def profiles(image,uv,local,knee,other,boundary,roi,quality):
    """Read raw colour edges across a rigid shell where the athlete matte ends."""
    count=28
    surface=np.zeros((count,3));normal=np.zeros((count,2));shift=np.zeros(count);weight=np.zeros(count)
    if not np.isfinite(uv).all():return surface,normal,shift,weight
    inds=cv2.convexHull(uv.astype('float32'),returnPoints=False).ravel()
    if len(inds)<3:return surface,normal,shift,weight
    start=uv[inds];edge=np.roll(start,-1,axis=0)-start
    length=np.linalg.norm(edge,axis=1);arc=np.r_[0,np.cumsum(length)]
    if arc[-1]<38:return surface,normal,shift,weight
    station=(.5+np.arange(count))*arc[-1]/count
    which=np.searchsorted(arc[1:],station);u=(station-arc[which])/length[which].clip(.001)
    at=start[which]+u[:,None]*edge[which];norm=np.column_stack((edge[which,1],-edge[which,0]))/length[which,None].clip(.001)
    norm*=np.where(((at-start.mean(0))*norm).sum(1)>0,1.,-1.)[:,None]
    shape=max(np.ptp(uv,axis=0));width=np.clip(shape*.21,6.,25.)
    offsets=np.linspace(-width,width,23);rad=np.clip(shape*.021,1.2,4.)
    x=at[:,None]+norm[:,None]*offsets[None,:,None]
    def read(pos):
        return cv2.remap(image,pos[:,:,0].astype('float32'),pos[:,:,1].astype('float32'),
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(float)
    inner=read(x-rad*norm[:,None]);outer=read(x+rad*norm[:,None])
    further=read(x+2.5*rad*norm[:,None])
    contrast=np.sqrt(np.mean((inner-outer)**2,axis=2))
    texture=np.sqrt(np.mean((further-outer)**2,axis=2))
    search=(x-roi[:2])*len(boundary)/roi[2]
    distance=map_coordinates(boundary,[search[:,:,1],search[:,:,0]],order=1,mode='constant',cval=60)*roi[2]/len(boundary)
    score=np.clip((contrast-2)/18,0,1)*np.exp(-.5*(distance/np.clip(shape*.075,4,12))**2)
    score*=np.exp(-.5*(texture/21)**2-.30*(offsets[None]/width)**2)
    best=score.argmax(1);rr=np.arange(count);peak=score[rr,best]
    face=x[rr,best];inside=((face>[3,3])&(face<[1917,1077])).all(1)
    # Shared silhouettes between crossed skates and the trouser/boot overlap
    # carry no observation of the exterior of that boot.
    away=np.linalg.norm(face[:,None]-other[None],axis=2).min(1)
    leg=knee-at;leg/=np.linalg.norm(leg,axis=1,keepdims=True).clip(.1)
    visible=np.clip((.92-(leg*norm).sum(1))/.30,0,1)*np.clip(away/(.22*shape)-.2,0,1)
    surface=local[inds[which]]*(1-u[:,None])+local[np.roll(inds,-1)[which]]*u[:,None]
    return surface,norm,offsets[best],inside*visible*quality*np.maximum(0,(peak-.18)/.82)


def measure(reg,out,path):
    from .rebuild_exposure_body import moving_projection
    rec,pts,shots,cam=calibration(reg);fn=ProgrammeMotion(path);scale=cam.info['metres_per_scene_unit']
    shell=equipment(fn.packet)[:,:14];n=len(pts);uv=np.empty((n,2,14,2))
    for i in range(0,n,100):
        ix=np.arange(i,min(i+100,n));pack=[]
        for sign in (-.5,0,.5):
            t=np.clip(fn.times[ix]+sign*cam.readout_times(ix),fn.times[0],fn.times[-1]);s=fn(t)
            xyz=s['joints'][:,[7,8],None]+np.einsum('nfij,fkj->nfki',s['rotations'][:,[7,8]],shell)
            pack.append(xyz.reshape(len(ix),28,3)/scale)
        uv[ix]=moving_projection(cam,np.stack(pack,1),ix)['uv'].reshape(len(ix),2,14,2)
    arrays=[[],[],[],[]];cv2.setNumThreads(1)
    for name in shots:
        ix=np.where(cam.shot_ids==name)[0]
        with np.load(out/'subject_review'/(name+'_wide_mask.npz')) as z:bits,roi,quality=z['mask_bits'],z['roi'],z['quality']
        with np.load(path.with_suffix('')/(name+'.npz')) as z:knees=z['joint55_uv'][:,[4,5]]
        for k,(pt,img) in enumerate(_official_frames(rec['source']['path'],pts[ix])):
            if pt!=pts[ix[k]]:raise ValueError('Wrong original skate exposure')
            mask=np.unpackbits(bits[k],axis=1).astype('uint8')
            band=cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
            distance=cv2.distanceTransform((band==0).astype('uint8'),cv2.DIST_L2,3)
            feet=uv[ix[k]]
            both=[profiles(img,feet[f],shell[f],knees[k,f],feet[1-f],distance,roi[k],quality[k]) for f in range(2)]
            for dest,value in zip(arrays,zip(*both)):dest.append(value)
        log(out,'native_skate_outline',shot=name)
    write_packet(path.with_suffix('')/'boot_outline.npz',pts=pts,local=np.array(arrays[0],np.float32),
                 normal=np.array(arrays[1],np.float32),shift=np.array(arrays[2],np.float32),
                 weight=np.array(arrays[3],np.float32),parameter_sha256=_sha256(path))


def fit(reg,out,path,events,version):
    rec,pts,shots,cam=calibration(reg);fn=ProgrammeMotion(path);packet=fn.packet;n=len(pts);ids=np.arange(n)
    p=packet['pelvis_world_m'];mat=quat_matrices(packet['local_quaternion']);scale=cam.info['metres_per_scene_unit']
    state=evaluate_fk(p,mat,packet,packet['mount_local_m']);j,R,gear,_=state;result=mat.copy()
    with np.load(path.with_suffix('')/'boot_outline.npz') as z:
        if str(z['parameter_sha256'])!=_sha256(path):raise ValueError('Wrong boot silhouette')
        local,normal,shift,confidence=[z[k] for k in ('local','normal','shift','weight')]
    with np.load(out/'subject_review/named_steel_flow.npz') as z:
        np.testing.assert_array_equal(z['pts'],pts);rail,read=z['curve'],z['quality']
    native=[]
    for name in shots:
        with np.load(path.with_suffix('')/(name+'.npz')) as z:native.append(z['skate6_uv'])
    native=np.concatenate(native);wgl,station,_=glide(gear,p,fn.times,json.loads(events.read_text(encoding='utf8')))
    D1=diags([-1.,1.],[0,1],shape=(n-1,n));D2=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n))
    smooth=kron(D1.T@D1/.008**2+D2.T@D2/.0029**2,eye(6))
    for f in (0,1):
        off=np.einsum('nij,nkj->nki',R[:,7+f],local[:,f]);xyz=off+j[:,7+f,None]
        _,jac=cam.with_jacobian(xyz/scale,ids)
        A=np.einsum('nkv,nkvi->nki',normal[:,f],jac/scale@differential(off))
        _,jac=cam.with_jacobian(gear[:,f]/scale,ids)
        B=jac/scale@differential(gear[:,f]-j[:,7+f,None]);br=B[:,3:]
        seen=confidence[:,f];allw=seen**2/(3.8**2*np.maximum(2.,seen.sum(1))[:,None])
        source=native[:,f,3:];segments=np.diff(source,axis=1)
        diff=rail[:,f,:,None]-source[:,None,:2]
        u=((diff*segments[:,None]).sum(-1)/(segments**2).sum(-1)[:,None].clip(.01)).clip(0,1)
        err=diff-u[:,:,:,None]*segments[:,None];k=np.linalg.norm(err,axis=3).argmin(2)
        rr=ids[:,None];cc=np.arange(rail.shape[2])[None];u=u[rr,cc,k];d=segments[rr,k]
        axis=np.stack((-d[:,:,1],d[:,:,0]),axis=2);axis/=np.linalg.norm(axis,axis=2,keepdims=True).clip(.01)
        railA=np.einsum('nkv,nkvi->nki',axis,(1-u[:,:,None,None])*br[rr,k]+u[:,:,None,None]*br[rr,k+1])
        railerr=(err[rr,cc,k]*axis).sum(2)
        mount=gear[:,f,3:]-j[:,7+f,None];point=np.einsum('nk,nkj->nj',station[:,f],gear[:,f,3:])
        pointJ=np.einsum('nk,nkij->nij',station[:,f],differential(mount))
        line=gear[:,f,5]-gear[:,f,3];L=np.linalg.norm(line[:,:2],axis=1).clip(.01)
        side=np.column_stack((-line[:,1]/L,line[:,0]/L,np.zeros(n)))
        yawJ=np.einsum('ni,nij->nj',side,differential(mount[:,2])-differential(mount[:,0]))/L[:,None]
        both=side[:-1]+side[1:];both/=np.linalg.norm(both,axis=1,keepdims=True).clip(.01)
        travel=np.diff(point,axis=0);slip=(travel*both).sum(1)
        speed=(travel[:,:2]*np.stack((both[:,1],-both[:,0]),1)).sum(1)
        U=-np.einsum('ni,nij->nj',both,pointJ[:-1])-.5*speed[:,None]*yawJ[:-1]
        V=np.einsum('ni,nij->nj',both,pointJ[1:])-.5*speed[:,None]*yawJ[1:]
        glide_weight=np.minimum(wgl[1:,f],wgl[:-1,f])**2/.005**2
        x=np.zeros((n,6))
        for iteration in range(6):
            exp=lambda a:np.einsum('nki,ni->nk',a,x)
            wo=allw/np.maximum(1,abs(shift[:,f]-exp(A))/5.)
            wr=read[:,f,None]**2/(rail.shape[2]*1.35**2)/np.maximum(1,abs(railerr-exp(railA))/5.)
            H=np.einsum('nk,nki,nkj->nij',wo,A,A)+np.einsum('nk,nki,nkj->nij',wr,railA,railA)
            rhs=np.einsum('nk,nk,nki->ni',wo,shift[:,f],A)+np.einsum('nk,nk,nki->ni',wr,railerr,railA)
            # Stable source-supported steel must remain within its visible strip.
            H+=np.einsum('nkvi,nkvj->nij',br,br)/(3*3.0**2)+np.eye(6)/.045**2
            H+=np.einsum('nkvi,nkvj->nij',B[:,:3],B[:,:3])/(3*13.0**2)
            H[:-1]+=U[:,:,None]*U[:,None,:]*glide_weight[:,None,None];H[1:]+=V[:,:,None]*V[:,None,:]*glide_weight[:,None,None]
            cross=block_matrix(U[:,:,None]*V[:,None,:]*glide_weight[:,None,None],1)
            rhs[:-1]-=U*(slip*glide_weight)[:,None];rhs[1:]-=V*(slip*glide_weight)[:,None]
            x=spsolve((block_matrix(H)+smooth+cross+cross.T).tocsc(),rhs.ravel()).reshape(n,6)
        for sec,limit in ((slice(0,3),.032),(slice(3,6),.045)):
            value=x[:,sec];value*=np.minimum(1,limit/np.linalg.norm(value,axis=1).clip(.001))[:,None]
        fixed=end_pose(fn,p,state,f,x[:,:3],x[:,3:],cam)
        for bone,rot in zip((1+f,4+f,7+f),fixed):result[:,bone]=rot
    result=repair(p,result,packet,anatomy_only=True)
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(packet,local_quaternion=make_quat(result)))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(path.parent/(version+'_phase.npz'),**dict(z))
    log(out,'full_rigid_shell_registration',path=str(dest),sha256=_sha256(dest));return dest
