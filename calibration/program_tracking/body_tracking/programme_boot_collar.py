"""Measure the visible tights/boot material boundary and register its location in each shoe."""
import cv2
import numpy as np
from .action_clip_input import _official_frames,_sha256
from .programme_seed import read_binding,write_packet,log


def candidates(image,nodes,knee,other,roi,mask):
    origin=nodes[0];direction=knee-origin;length=np.linalg.norm(direction)
    extent=max(np.linalg.norm(nodes[5]-nodes[3]),np.linalg.norm(origin-nodes[4])*1.30,12)
    offsets=np.linspace(-.68,.68,47)
    if length<max(.26*extent,6.) or np.any(origin<[-10,-10]) or np.any(origin>[1929,1089]):
        return np.zeros(len(offsets)),np.zeros(2),extent
    e=direction/length;side=np.array([-e[1],e[0]])
    # The mean material colour on either side of the collar stays measurable
    # even when glare hides the projected steel or the shoe is end-on.
    ww=np.clip(extent*.068,2,13);dd=np.clip(extent*.060,2.,10.)
    centres=origin+extent*offsets[:,None]*e
    coords=(centres[:,None,None]+dd*np.array([-2.,-1.,1.,2.])[None,:,None,None]*e+
            ww*np.array([-1.,-.5,0,.5,1])[None,None,:,None]*side)
    flat=coords.reshape(len(offsets),-1,2).astype('float32')
    px=cv2.remap(image,flat[:,:,0],flat[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    px=px.reshape(len(offsets),4,5,3).astype(float)
    warmth=px[:,:,:,2]-px[:,:,:,0];lum=px.mean(3)
    contrast=warmth[:,2:].mean(1)-warmth[:,:2].mean(1)
    bright=lum[:,:2].mean(1)-lum[:,2:].mean(1)
    evidence=np.median(contrast+.24*bright,axis=1)
    above=np.median(warmth[:,2:],axis=(1,2))
    consistent=(contrast>.5).mean(1);score=np.clip((evidence-2.0)/21.,0,1)
    score*=np.clip((above-4.)/15,0,1)*consistent
    cip=np.rint((flat-roi[:2])*len(mask)/roi[2]).astype(int)
    inside=((cip>=0)&(cip<len(mask))).all(2)
    cl=cip.clip(0,len(mask)-1);fg=(mask[cl[:,:,1],cl[:,:,0]]*inside).reshape(len(offsets),4,5)
    score*=np.clip((fg[:,2:].mean((1,2))-.28)/.54,0,1)
    score*=((centres[:,0]>3)&(centres[:,0]<1916)&(centres[:,1]>3)&(centres[:,1]<1076))
    # The other leg crossing this search strip invalidates its colour boundary.
    separation=np.linalg.norm(centres[:,None]-other[None,:3],axis=2).min(1)
    score*=np.clip((separation/extent-.08)/.28,0,1)
    return score,e,extent


def measure(reg,out,path):
    rec,clock,offsets,names=read_binding(reg);detail=path.with_suffix('')
    output=[];weight=[];normals=[];cv2.setNumThreads(1)
    grid=np.linspace(-.68,.68,47)
    trans=6.*(grid[:,None]-grid[None])**2
    for shot,lo,hi in zip(names,offsets[:-1],offsets[1:]):
        with np.load(detail/(shot+'.npz')) as z:boots=z['skate6_uv'];joints=z['joint55_uv']
        with np.load(out/'subject_review'/(shot+'_wide_mask.npz')) as z:
            roi,bits=z['roi'],z['mask_bits'];np.testing.assert_array_equal(z['pts'],clock[lo:hi])
        score=[];directions=[];scale=[]
        for i,(pt,img) in enumerate(_official_frames(rec['source']['path'],clock[lo:hi])):
            if pt!=clock[lo+i]:raise ValueError('Wrong original colour exposure')
            mask=np.unpackbits(bits[i],axis=1)
            reading=[candidates(img,boots[i,f],joints[i,4+f],boots[i,1-f],roi[i],mask) for f in (0,1)]
            s,e,l=zip(*reading);score.append(s);directions.append(e);scale.append(l)
        score=np.asarray(score);directions=np.asarray(directions);scale=np.asarray(scale)
        station=np.zeros_like(scale);confidence=np.zeros_like(scale);nf=len(score)
        for f in (0,1):
            sc=score[:,f];cost=-1.8*sc+1.2*grid[None]**2
            best=cost[0];back=np.zeros(sc.shape,int)
            for i in range(1,nf):
                a=best[:,None]+trans;back[i]=a.argmin(0);best=a.min(0)+cost[i]
            ids=np.zeros(nf,int);ids[-1]=best.argmin()
            for i in range(nf-1,0,-1):ids[i-1]=back[i,ids[i]]
            rr=np.arange(nf);best=sc[rr,ids]
            far=abs(grid[None]-grid[ids,None])>.24
            distinct=(best-np.where(far,sc,0).max(1)).clip(0,1)
            station[:,f]=grid[ids]*scale[:,f]
            confidence[:,f]=best*np.clip((best-.22)/.43,0,1)*(.25+.75*distinct)
        output.extend(station);normals.extend(directions);weight.extend(confidence)
        log(out,'native_boot_collar',shot=shot,supported=int((confidence>.18).sum()))
    write_packet(detail/'native_collar.npz',pts=clock,normal=normals,displacement_px=output,
                 quality=weight,source_sha256=rec['source']['sha256'],parameter_sha256=_sha256(path))


def fit(reg,out,path,version):
    from scipy.optimize import least_squares
    from scipy.sparse import diags,kron,eye
    from scipy.sparse.linalg import spsolve
    from scipy.spatial.transform import Rotation
    from .programme_world_motion import ProgrammeMotion,quat_matrices,make_quat,evaluate_fk
    from .programme_world_fit import calibration
    from .programme_rail_refinement import differential,block_matrix,end_pose
    from .programme_transport_stability import repair
    from .programme_world_ik import unit
    fn=ProgrammeMotion(path);packet=fn.packet;rec,pts,names,cam=calibration(reg)
    n=len(pts);ii=np.arange(n);scale=cam.info['metres_per_scene_unit'];p=packet['pelvis_world_m']
    mat=quat_matrices(packet['local_quaternion']);mount=packet['mount_local_m'];s=evaluate_fk(p,mat,packet,mount)
    result=mat.copy();folder=path.with_suffix('')
    with np.load(folder/'native_collar.npz') as z:
        if str(z['parameter_sha256'])!=_sha256(path):raise ValueError('Wrong garment projection')
        normals,disp,confidence=z['normal'],z['displacement_px'],z['quality']
    with np.load(out/'subject_review/named_steel_flow.npz') as z:
        if str(z['source_sha256'])!=rec['source']['sha256']:raise ValueError('Wrong observed steel')
        np.testing.assert_array_equal(z['pts'],pts);rail,rw=z['curve'],z['quality']
    native=[]
    for name in names:
        with np.load(folder/(name+'.npz')) as z:native.append(z['skate6_uv'])
    native=np.concatenate(native);models=[]
    D1=diags([-1.,1.],[0,1],shape=(n-1,n));D2=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n))
    smooth=kron(D1.T@D1/.012**2+D2.T@D2/.004**2,eye(6))
    for f in (0,1):
        R=s[1][:,7+f];at=s[0][:,7+f];uv=native[:,f];no=normals[:,f];weight=confidence[:,f]
        _,J=cam.with_jacobian(s[2][:,f]/scale,ii);J=J/scale@R[:,None]
        ray=unit(cam.midpoint['centre']*scale-at)
        view=(R.transpose(0,2,1)@ray[:,:,None]).squeeze(-1)
        A=np.einsum('ni,nij->nj',no,J[:,0])
        # Tights cover a portion of the shoe. The colour change is often
        # far below the structural collar; calibrate the material in boot axes.
        H=np.column_stack((A,A[:,0]*view[:,0],A[:,2]*view[:,2]))
        good=weight>.36
        def fit_material(sel):
            def residual(x):return np.r_[(H[sel]@x-disp[sel,f])*weight[sel],[x[3]/.025,x[4]/.025]]
            return least_squares(residual,[0,-.08,0,.012,.012],loss='soft_l1',f_scale=5.,
                    bounds=([-.04,-.135,-.065,-.01,-.025],[.04,-.005,.09,.052,.07])).x
        model=fit_material(good);models.append(model.tolist())
        material=mount[f,0]+model[:3]+np.column_stack((view[:,0]*model[3],np.zeros(n),view[:,2]*model[4]))
        # Offset measured in the native image is normal to the colour band.
        residual=disp[:,f]-H@model
        jac_cuff=(no[:,None]@J[:,0]@differential(material)).squeeze(1)
        B=J@differential(np.broadcast_to(mount[f],(n,6,3)))
        steel=uv[:,3:];seg=steel[:,1:]-steel[:,:2]
        to=rail[:,f,:,None]-steel[:,None,:2]
        u=np.clip((to*seg[:,None]).sum(3)/np.square(seg[:,None]).sum(3).clip(.01),0,1)
        delta=to-u[:,:,:,None]*seg[:,None];closest=np.linalg.norm(delta,axis=3).argmin(2)
        ix=np.arange(n)[:,None];kk=np.arange(rail.shape[2])[None];u=u[ix,kk,closest]
        rail_delta=delta[ix,kk,closest]
        # Match perpendicular to the visible steel. Tangential position of
        # the ends of a partial highlight does not fix a material endpoint.
        tangent=unit(seg[ix,closest]);perp=np.stack((-tangent[:,:,1],tangent[:,:,0]),2)
        railJ=(perp[:,:,None]@(B[ix,3+closest]*(1-u[:,:,None,None])+B[ix,4+closest]*u[:,:,None,None])).squeeze(2)
        rail_res=(rail_delta*perp).sum(2)
        x=np.zeros((n,6))
        for _ in range(5):
            err=residual-(jac_cuff*x).sum(1)
            w=weight**2/4.0**2/np.maximum(1,abs(err)/5.)
            w*=np.exp(-.5*(residual/35.)**2)
            normal=jac_cuff[:,:,None]*jac_cuff[:,None,:]*w[:,None,None]
            rhs=jac_cuff*(w*residual)[:,None]
            wr=rw[:,f,None]/2.1**2/rail.shape[2]/np.maximum(1,abs(rail_res-np.einsum('nkj,nj->nk',railJ,x))/3.)
            normal+=np.einsum('nki,nkj,nk->nij',railJ,railJ,wr)
            rhs+=np.einsum('nki,nk->ni',railJ,wr*rail_res)
            # Keep the visible rail stable while the cuff/boot rotates about it.
            normal+=np.einsum('nkci,nkcj->nij',B[:,3:],B[:,3:])/(3*3.1**2)
            normal+=np.eye(6)/.060**2
            x=spsolve((block_matrix(normal)+smooth).tocsc(),rhs.ravel()).reshape(n,6)
        dp=(R@x[:,:3,None]).squeeze(-1);dr=(R@x[:,3:,None]).squeeze(-1)
        for bone,new in zip((1+f,4+f,7+f),end_pose(fn,p,s,f,dp,dr,cam)):result[:,bone]=new
    result=repair(p,result,packet,anatomy_only=True)
    dest=path.parent/(version+'.npz')
    write_packet(dest,**dict(packet,local_quaternion=make_quat(result)))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(path.parent/(version+'_phase.npz'),**dict(z))
    log(out,'source_boot_garment',garment_offset_and_view_terms_m=models,path=str(dest),sha256=_sha256(dest))
    return dest
