"""Native exposed boot outlines when tights cover the shaft of the physical boot."""
import json

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .action_clip_input import _official_frames,_sha256
from .programme_seed import log,write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,make_quat,quat_matrices,evaluate_fk
from .programme_world_player import equipment
from .rebuild_exposure_body import moving_projection


def shell_projection(reg,path,*,with_depth=False,material_shell=None):
    rec,pts,shots,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    np.testing.assert_array_equal(pts,p['pts'])
    if str(p['camera_sha256'])!=rec['camera']['sha256'] or str(p['source_sha256'])!=rec['source']['sha256']:
        raise ValueError('Wrong native camera or source for boot projection')
    shell=equipment(p)[:,:14] if material_shell is None else np.asarray(material_shell)
    if shell.shape!=(2,14,3) or not np.isfinite(shell).all():
        raise ValueError('Invalid local boot material')
    uv=[];depth=[];scale=cam.info['metres_per_scene_unit']
    for start in range(0,len(pts),128):
        ix=np.arange(start,min(len(pts),start+128));tau=cam.readout_times(ix);world=[]
        for fraction in (-.5,0,.5):
            y=fn(np.clip(fn.times[ix]+fraction*tau,fn.times[0],fn.times[-1]))
            v=y['joints'][:,[7,8],None]+np.einsum('nfij,fkj->nfki',y['rotations'][:,[7,8]],shell)
            world.append(v.reshape(len(ix),28,3)/scale)
        projected=moving_projection(cam,np.stack(world,axis=1),ix)
        uv.append(projected['uv'].reshape(len(ix),2,14,2))
        if with_depth:
            ray=projected['world']-cam.midpoint['centre'][ix,None]
            z=np.einsum('ni,nki->nk',cam.midpoint['rotation'][ix,2],ray)*scale
            depth.append(z.reshape(len(ix),2,14))
    base=rec,pts,shots,cam,shell,np.concatenate(uv)
    return (*base,np.concatenate(depth)) if with_depth else base


def lower_edges(local,uv):
    hull=cv2.convexHull(np.ascontiguousarray(uv,dtype=np.float32),returnPoints=False).ravel()
    refs=[];normals=[];pixels=[]
    sole,cuff=local[0,1],local[4,1];mid=uv.mean(0)
    for a,b in zip(hull,np.roll(hull,-1)):
        delta=uv[b]-uv[a];length=np.linalg.norm(delta)
        if length<1.2:continue
        normal=np.array([-delta[1],delta[0]])/length
        if normal@(.5*(uv[a]+uv[b])-mid)<0:normal=-normal
        for f in np.linspace(.06,.94,6):
            m=(1-f)*local[a]+f*local[b]
            if m[1]>sole+.34*(cuff-sole):continue
            refs.append(m);normals.append(normal);pixels.append(uv[a]+f*delta)
    return tuple(np.asarray(x).reshape(-1,n) for x,n in ((refs,3),(normals,2),(pixels,2)))


def read_material_colours(video,profile):
    rows=profile['material_colour_reads'];pixels=[]
    for r,(stamp,im) in zip(rows,_official_frames(video,[round(v['t']*12800) for v in rows])):
        if stamp!=round(r['t']*12800):raise ValueError('Colour read on different source exposure')
        pair=[]
        for key in ('white','tights'):
            x,y=r[key];lab=cv2.cvtColor(im[y-2:y+3,x-2:x+3],cv2.COLOR_BGR2LAB)
            pair.append(np.median(lab.reshape(-1,3),axis=0))
        pixels.append(pair)
    return np.asarray(pixels)


def metal_normal_reads(image,runner,sole,visible=None):
    # The runner can be dark against ice or bright against a dark background.
    # Find a narrow ridge with contrast on both sides, supported along its length.
    frac=np.linspace(.14,.86,5)[:,None]
    p=np.concatenate([a+frac*(b-a) for a,b in zip(runner[:-1],runner[1:])])
    delta=np.repeat(np.diff(runner,axis=0),len(frac),axis=0)
    length=np.linalg.norm(delta,axis=1);total=np.linalg.norm(np.diff(runner,axis=0),axis=1).sum()
    if total<20:return None
    norm=np.stack([-delta[:,1],delta[:,0]],1)/np.maximum(length[:,None],1e-6)
    norm*=np.where(np.sum(norm*(p-sole),axis=1)>0,1,-1)[:,None]
    span=int(np.clip(total*.065,3,8));offsets=np.arange(-span,span+.5,.5)
    pos=p[:,None]+norm[:,None]*offsets[None,:,None]
    # A board, the other shoe or the image border can cover only one end.
    # A hidden sample must not vote for the offset of the remaining metal.
    valid=(length[:,None]>=4)&((pos>=5)&(pos<np.asarray(image.shape[1::-1])-5)).all(2)
    if visible is not None:valid&=visible(pos)
    if np.count_nonzero(valid.any(1))<3:return None
    low=np.maximum(0,np.floor(pos[valid].min(0)-6).astype(int))
    high=np.minimum(image.shape[1::-1],np.ceil(pos[valid].max(0)+7).astype(int))
    grey=cv2.cvtColor(image[low[1]:high[1],low[0]:high[0]],cv2.COLOR_BGR2GRAY).astype('f')
    def read(d):
        xy=pos-low+d*norm[:,None]
        return cv2.remap(grey,xy[:,:,0].astype('f'),xy[:,:,1].astype('f'),cv2.INTER_LINEAR)
    centre=read(0);inside=read(-2.8)-centre;outside=read(2.8)-centre
    response=np.maximum(np.minimum(inside,outside),np.minimum(-inside,-outside))
    # The fixed geometry supplies the search direction, not the winning pixel.
    response=np.maximum(0,response)*np.exp(-.5*(offsets/(.80*span))**2)
    response=np.where(valid,response,0.)
    # Pool nearby samples on the same half of the rocker. The projected
    # direction and material contrast can differ between its two halves.
    pool=np.zeros_like(response)
    for section in (slice(0,5),slice(5,10)):
        for col in range(response.shape[1]):
            votes=response[section,col][valid[section,col]]
            if len(votes)>=3:pool[section,col]=np.median(votes)
    score=np.where(valid,.65*response+.35*pool,-1)
    id=score.argmax(1);peak=response[np.arange(len(p)),id]
    weight=np.clip((peak-2.8)/13,0,1)
    weight*=valid[np.arange(len(p)),id]&(pool[np.arange(len(p)),id]>3)
    return norm,offsets[id],weight


def board_visibility(image,t,section):
    anchors=np.asarray(section['anchors']);y0,y1=section['rows']
    if t<anchors[0,0] or t>anchors[-1,0]:return None
    x0,x1=[np.interp(t,anchors[:,0],anchors[:,k]) for k in (1,2)]
    slope=(x1-x0)/(y1-y0);side=1 if section['side_of_image']=='left' else -1
    y=np.arange(y0,y1,6);centre=x0+(y-y0)*slope
    shifts=np.arange(-24,25);u=np.rint(centre[:,None]+shifts).astype(int)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    outside=(u+7*side).clip(0,gray.shape[1]-1);inside=(u-7*side).clip(0,gray.shape[1]-1)
    contrast=gray[y[:,None],outside].astype(float)-gray[y[:,None],inside]
    score=np.median(contrast,axis=0)-.22*abs(shifts)
    offset=shifts[score.argmax()] if score.max()>9 else 0
    def visible(points):
        edge=x0+offset+(points[...,1]-y0)*slope
        return side*(points[...,0]-edge)>3.
    return visible


def measure(reg,out,path,events):
    rec,pts,shots,cam,shell,uv=shell_projection(reg,path)
    doc=json.loads(events.read_text(encoding='utf8'));profile=doc['footwear_appearance']
    if doc['source_sha256']!=rec['source']['sha256'] or profile['coverage']!='tights_over_cuff':
        raise ValueError('Missing bound partial-boot appearance')
    video=rec['source']['path'];colours=read_material_colours(video,profile)
    white,tights=np.median(colours[:,:,1:],axis=0);direction=tights-white
    distance=np.linalg.norm(direction)
    if distance<3:raise ValueError('Original tights and leather samples are indistinguishable')
    direction/=distance;count=len(pts);K=14*6+max(len(r['outline']) for r in profile['exposed_outline_reads'])
    local=np.zeros((count,2,K,3),np.float32);normal=np.zeros((count,2,K,2),np.float32)
    predicted=normal.copy();offset=np.zeros((count,2,K),np.float32);confidence=np.zeros_like(offset)
    manual=np.zeros_like(offset,bool);hold=np.zeros_like(manual)
    rail_norm=np.zeros((count,2,10,2),np.float32);rail_offset=np.zeros((count,2,10),np.float32);rail_weight=np.zeros_like(rail_offset)
    manual_rows={(round(r['t']*12800),int(r['side']=='right')):r for r in profile['exposed_outline_reads']}
    cv2.setNumThreads(2);index=0
    for shot in shots:
        board=next((r for r in profile.get('near_board',[]) if r['shot']==shot),None)
        with np.load(out/'subject_review'/(shot+'_wide_mask.npz')) as mask,np.load(path.with_suffix('')/(shot+'.npz')) as original:
            clock=original['pts'];runner=original['skate6_uv'];np.testing.assert_array_equal(mask['pts'],clock)
            np.testing.assert_array_equal(pts[index:index+len(clock)],clock)
            roi,bits=mask['roi'],mask['mask_bits']
        with np.load(out/'subject_review'/(shot+'_limbs.npz')) as raw:
            np.testing.assert_array_equal(raw['pts'],clock)
            if str(raw['source_sha256'])!=rec['source']['sha256']:raise ValueError('Wrong native foot landmarks')
            footmarks=raw['whole'][:,17:23].reshape(len(clock),2,3,-1)
        for k,(stamp,im) in enumerate(_official_frames(video,clock)):
            i=index+k;foreground=np.unpackbits(bits[k],axis=1).astype(np.uint8)
            t=stamp*doc['time_base'][0]/doc['time_base'][1]
            on_ice_side=board_visibility(im,t,board) if board else None
            fg=cv2.dilate(foreground,np.ones((3,3),np.uint8))
            for s in (0,1):
                if any(e['range'][0]<=t<=e['range'][1] and e.get('both_boots_below_image') for e in doc.get('lower_body_crop',[])):continue
                if any(e['range'][0]<=t<e['range'][1] and s==int(e['side']=='right') for e in doc.get('hidden_free_skate',[])):continue
                held=(k//4)%7==3 or any(manual_rows.get((stamp,f),{}).get('role')=='check' for f in (0,1))
                hold[i,s,:14*6]=held
                other=cv2.convexHull(uv[i,1-s].astype('f'));span=np.ptp(uv[i,s],axis=0).max()
                margin=np.clip(span*.045,2,5)
                marks=footmarks[k,s];good=marks[:,2]>1.7
                identity=(np.linalg.norm(marks[good,:2].mean(0)-uv[i,s].mean(0)) if good.any() else np.inf)
                associated=np.isfinite(identity) and identity<=max(15,span*.66)
                if associated and not held:
                    def metal_visible(points):
                        # Keep the sole and steel eligible when the only exposed
                        # feature of this half-covered shoe is its runner.
                        shape=points.shape[:-1];pts2=points.reshape(-1,2)
                        lower=np.floor(pts2.min(0)-margin-2).astype(int)
                        upper=np.ceil(pts2.max(0)+margin+3).astype(int)
                        mask=np.zeros((upper[1]-lower[1],upper[0]-lower[0]),np.uint8)
                        cv2.fillConvexPoly(mask,np.rint(other[:,0]-lower).astype(np.int32),1)
                        r=int(np.ceil(margin));mask=cv2.dilate(mask,np.ones((2*r+1,2*r+1),np.uint8))
                        xy=np.rint(pts2-lower).astype(int)
                        clear=(mask[xy[:,1],xy[:,0]]==0).reshape(shape)
                        if on_ice_side is not None:clear&=on_ice_side(points)
                        return clear
                    steel=metal_normal_reads(im,runner[k,s,3:],runner[k,s,1:3].mean(0),metal_visible)
                    if steel is not None:rail_norm[i,s],rail_offset[i,s],rail_weight[i,s]=steel
                refs,norms,pix=lower_edges(shell[s],uv[i,s]);used=len(refs)
                if not used:continue
                for r,point in enumerate(manual_rows.get((stamp,s),{}).get('outline',[])):
                    # Bound a native outline reading to the nearest lower
                    # exterior arc. The unobserved shaft is never eligible.
                    n=used+r;a=np.linalg.norm(pix-point,axis=1).argmin()
                    local[i,s,n]=refs[a];normal[i,s,n]=norms[a];predicted[i,s,n]=pix[a]
                    offset[i,s,n]=norms[a]@(point-pix[a]);confidence[i,s,n]=1
                    manual[i,s,n]=True;hold[i,s,n]=manual_rows[stamp,s]['role']=='check'
                lo=np.floor(pix.min(0)-28).astype(int).clip([0,0],[1919,1079])
                hi=np.ceil(pix.max(0)+29).astype(int).clip([0,0],[1920,1080])
                if min(hi-lo)<10:continue
                x,y=lo;right,bottom=hi
                lab=cv2.cvtColor(im[y:bottom,x:right],cv2.COLOR_BGR2LAB).astype(np.float32)
                offsets=np.arange(-int(np.clip(span*.12,4,14)),int(np.clip(span*.12,4,14))+1)
                pos=pix[:,None]+norms[:,None]*offsets[None,:,None];rel=pos-lo
                def sample(delta):
                    xy=rel+delta*norms[:,None]
                    return cv2.remap(lab,xy[:,:,0].astype('f'),xy[:,:,1].astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                inside,outer=sample(-margin),sample(margin)
                inside_warm=(inside[:,:,1:]-white)@direction
                outside_warm=(outer[:,:,1:]-white)@direction
                white_inside=np.clip((.75*distance-inside_warm)/max(3,.45*distance),0,1)
                # A white-to-tan transition can be perfectly sharp inside the
                # shoe. It carries no evidence about the external cuff or sole.
                not_tights=np.clip((.75*distance-outside_warm)/max(3,.40*distance),0,1)
                contrast=np.linalg.norm((inside-outer)*[1.,.55,.55],axis=-1)
                rgb_gain=np.clip((contrast-2)/15,0,1)*white_inside*not_tights
                rgb_gain*=np.clip((inside[:,:,0]-65)/45,0,1)
                near=(pos-roi[k,:2])*len(fg)/roi[k,2];xy=np.rint(near).astype(int)
                valid=((xy>=0)&(xy<len(fg))).all(2)
                xy=xy.clip(0,len(fg)-1);rgb_gain*=fg[xy[:,:,1],xy[:,:,0]]*valid
                if not associated:continue
                score=rgb_gain*np.exp(-.5*(offsets/max(3,.085*span))**2)
                if on_ice_side is not None:score*=on_ice_side(pos)
                winner=score.argmax(1);row=np.arange(used);peak=score[row,winner];dist=offsets[winner]
                separate=np.array([cv2.pointPolygonTest(other,tuple(pt),True)<-margin for pt in pos[row,winner]])
                visible=(pix[:,0]>2)&(pix[:,0]<1917)&(pix[:,1]>2)&(pix[:,1]<1077)&separate
                local[i,s,:used]=refs;normal[i,s,:used]=norms;predicted[i,s,:used]=pix
                offset[i,s,:used]=dist;confidence[i,s,:used]=np.where(visible&(peak>.20),peak,0)
        index+=len(clock)
    file=path.with_suffix('')/('exposed_boot_outline_'+_sha256(events)[:12]+'.npz')
    write_packet(file,pts=pts,material=local,normal=normal,uv=predicted,offset=offset,weight=confidence,
                 manual=manual,hold=hold,colours_lab=colours,source_sha256=rec['source']['sha256'],
                 rail_norm=rail_norm,rail_offset=rail_offset,rail_weight=rail_weight,
                 parameter_sha256=_sha256(path),events_sha256=_sha256(events))
    log(out,'partial_boot_native',path=str(file),covered='cuff',exposures=(confidence.max((1,2))>0).sum().item())
    return file


def fit(reg,out,path,events,evidence,version,*,motion_reference=None):
    """Fit the exposed material through continuous hip, knee and ankle rotations."""
    import torch
    from scipy.ndimage import maximum_filter1d
    from pytorch3d.transforms import axis_angle_to_matrix
    rec,pts,shots,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    root=p['pelvis_world_m'];rot=quat_matrices(p['local_quaternion'])
    j,R,gear,_=evaluate_fk(root,rot,p,p['mount_local_m'])
    result=p['local_quaternion'].copy();n=len(pts);scale=cam.info['metres_per_scene_unit']
    with np.load(evidence) as z:
        np.testing.assert_array_equal(z['pts'],pts)
        for key,fp in [('parameter_sha256',_sha256(path)),('source_sha256',rec['source']['sha256']),('events_sha256',_sha256(events))]:
            if str(z[key])!=fp:raise ValueError('Wrong exposed boot evidence: '+key)
        held=z['hold'];weights=z['weight']*(~held);manual=z['manual'];material=z['material'];normal=z['normal'];offset=z['offset']
        rail_norm=z['rail_norm'];rail_offset=z['rail_offset'];rail_weight=z['rail_weight']
    with np.load(out/'subject_review/named_steel_flow.npz') as z:
        np.testing.assert_array_equal(z['pts'],pts)
        if str(z['source_sha256'])!=rec['source']['sha256']:raise ValueError('Different steel source')
        steel=np.nan_to_num(z['curve']);steel_q=z['quality']
    native=[]
    for shot in shots:
        with np.load(path.with_suffix('')/(shot+'.npz')) as z:native.append(z['skate6_uv'])
    uv=np.concatenate(native)
    motion_links=[]
    if motion_reference is not None:
        f0=motion_reference.with_suffix('')
        film=[]
        for shot in shots:
            with np.load(f0/(shot+'.npz')) as z:film.append(z['skate6_uv'])
        film=np.concatenate(film)
        with np.load(f0/'source_motion.npz') as z:
            np.testing.assert_array_equal(z['pts'],pts)
            if str(z['parameter_sha256'])!=_sha256(motion_reference) or str(z['source_sha256'])!=rec['source']['sha256']:
                raise ValueError('Wrong source flow')
            for lag,delta,score in [(1,'motion','weight'),(4,'lag4','weight4')]:
                flow=z[delta][:,-12:].reshape(n,2,6,2);conf=z[score][:,-12:].reshape(n,2,6)
                match=np.exp(-.5*(np.linalg.norm(film-uv,axis=-1)/7.0)**2)
                conf[lag:]*=match[:-lag]*match[lag:]*(cam.shot_ids[lag:]==cam.shot_ids[:-lag])[:,None,None]
                motion_links.append((lag,flow,conf))
    def T(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    def ix(x):return torch.as_tensor(x,dtype=torch.long,device='cuda')
    def robust(x):return torch.sqrt(1+x)-1
    # Uniform cubic basis gives continuous angular velocity and acceleration
    # at knots. Corrections decay when the footage stops supporting them.
    u=np.arange(n)/4;f=u%1
    basis=T(np.stack([(1-f)**3,3*f**3-6*f*f+4,-3*f**3+3*f*f+3*f+1,f**3],1)/6)
    knot=ix(np.floor(u).astype(int)[:,None]+np.arange(4));counts=[]
    for side in (0,1):
        hip,knee,ankle=1+side,4+side,7+side
        visible=np.maximum(weights[:,side].max(1),rail_weight[:,side].mean(1))
        strength=gaussian_filter1d(maximum_filter1d(visible,9),2.1)
        frame,slot=np.where(weights[:,side]>0)
        if not visible.any():counts.append(0);continue
        counts.append(len(frame));m=material[frame,side,slot];vec=np.einsum('nij,nj->ni',R[frame,ankle],m)
        rows=[]
        for a in range(0,len(frame),8192):
            ff=frame[a:a+8192];jj=vec[a:a+8192]
            _,der=cam.with_jacobian((j[ff,ankle]+jj)[:,None]/scale,ff)
            rows.extend(np.einsum('ni,nij->nj',normal[ff,side,slot[a:a+8192]],der[:,0])/scale)
        row=T(np.asarray(rows).reshape(-1,3));frames=ix(frame);lever=T(vec);off=T(offset[frame,side,slot])
        hand=T(manual[frame,side,slot]);w=T(weights[frame,side,slot]);gain=T(strength)
        norm=gain.sum().clamp_min(1);known=T(steel_q[:,side]);line=T(steel[:,side]);current=T(uv[:,side,3:])
        _,J=cam.with_jacobian(gear[:,side]/scale,np.arange(n));J=T(J/scale)
        rail_lever=T(gear[:,side,3:]-j[:,ankle,None])
        full_lever=T(gear[:,side]-j[:,ankle,None]);base_nodes=T(uv[:,side])
        links=[]
        for lag,flow,conf in motion_links:
            keep=(~held[:,side].any(1))&(strength>.02)
            ww=conf[lag:,side,1:]*keep[lag:,None]*keep[:-lag,None]
            links.append((lag,T(flow[lag:,side,1:]),T(ww)))
        photo_norm=T(rail_norm[:,side]);photo_d=T(rail_offset[:,side]);photo_w=T(rail_weight[:,side])
        fractions=T(np.linspace(.14,.86,5))[None,None,:,None]
        r1=T(R[:,hip]);rk=T(rot[:,knee]);ra=T(R[:,ankle])
        thigh0=T(j[:,knee]-j[:,hip]);end0=T(j[:,ankle]-j[:,hip])
        seg1=T(p['rest'][knee]-p['rest'][hip]);seg2=T(p['rest'][ankle]-p['rest'][knee])
        oldflex=T(np.arctan2(rot[:,knee,2,1],rot[:,knee,1,1]))
        controls=torch.nn.Parameter(T(np.zeros((int(knot.max())+1,7))))
        def forward():
            par=(controls[knot]*basis[:,:,None]).sum(1)*gain[:,None]
            thigh=r1@axis_angle_to_matrix(par[:,:3]);angle=par[:,3]
            shin=thigh@rk@axis_angle_to_matrix(torch.stack([angle,0*angle,0*angle],1))
            boot=ra@axis_angle_to_matrix(par[:,4:]);change=boot@ra.transpose(-1,-2)-torch.eye(3,device='cuda')
            dk=thigh@seg1-thigh0;da=dk+thigh0+shin@seg2-end0
            return par,thigh,shin,boot,change,dk,da
        opt=torch.optim.Adam([controls],lr=.008)
        for step in range(145):
            par,thigh,shin,boot,change,dk,da=forward()
            shift=da[frames]+(change[frames]@lever[:,:,None]).squeeze(-1)
            miss=robust(((row*shift).sum(1)-off).square()/2.2**2)
            loss=(miss*w).sum()/w.sum().clamp_min(1)+.020*(miss*hand).sum()/hand.sum().clamp_min(1)
            dg=da[:,None]+(change[:,None]@rail_lever[:,:,:,None]).squeeze(-1)
            full_dg=da[:,None]+(change[:,None]@full_lever[:,:,:,None]).squeeze(-1)
            full_du=(J@full_dg[:,:,:,None]).squeeze(-1);du=full_du[:,3:];now=current+du
            for lag,flow,confidence in links:
                observed=base_nodes[:,1:]+full_du[:,1:]
                drift=(observed[lag:]-observed[:-lag]-flow).square().sum(-1)
                loss+=(.85 if lag==1 else .65)*(confidence*robust(drift/(2.0 if lag==1 else 3.0)**2)).sum()/confidence.sum().clamp_min(1)
            seg=now[:,1:]-now[:,:-1];v=line[:,:,None]-now[:,None,:-1]
            alpha=((v*seg[:,None]).sum(-1)/seg.square().sum(-1)[:,None].clamp_min(.1)).clamp(0,1)
            err=(v-alpha[:,:,:,None]*seg[:,None]).square().sum(-1).amin(2)
            loss+=.9*(known*gain*robust(err/1.9**2).mean(1)).sum()/norm
            rail_step=(du[:,:-1,None]+fractions*(du[:,1:,None]-du[:,:-1,None])).reshape(n,10,2)
            ridge_err=((rail_step*photo_norm).sum(-1)-photo_d).square()
            loss+=1.05*(photo_w*robust(ridge_err/1.65**2)).sum()/photo_w.sum().clamp_min(1)
            loss+=.25*(gain*robust(du.square().sum(-1)/2.6**2).mean(1)).sum()/norm
            loss+=.10*(dk.square().sum()/.024**2+da.square().sum()/.022**2)/norm
            loss+=.045*par.square().sum()/norm/.13**2
            loss+=.4*(torch.diff(dg,n=2,dim=0).square().sum()/3+torch.diff(dk,n=2,dim=0).square().sum())/norm/.0037**2
            loss+=.45*torch.diff(dg,n=3,dim=0).square().sum()/3/norm/.0027**2
            loss+=2*torch.relu(torch.minimum(oldflex,oldflex*0-.035)-oldflex-par[:,3]).square().sum()/norm/.035**2
            opt.zero_grad();loss.backward();opt.step()
            if step in (70,105,131):opt.param_groups[0]['lr']*=.43
        with torch.no_grad():_,thigh,shin,boot,_,_,_=forward()
        thigh,shin,boot=(x.cpu().numpy() for x in (thigh,shin,boot))
        active=np.flatnonzero(strength>1e-6);bones=[hip,knee,ankle]
        local=np.stack((R[:,0].transpose(0,2,1)@thigh,thigh.transpose(0,2,1)@shin,shin.transpose(0,2,1)@boot),1)
        q=make_quat(local[active]);prev=result[np.ix_(active,bones)]
        result[np.ix_(active,bones)]=np.where((q*prev).sum(2,keepdims=True)<0,-q,q)
    dest=path.parent/(version+'.npz')
    fields=dict(p,local_quaternion=result,skate_appearance='tights_over_cuff',exposed_boot_observations_sha256=_sha256(evidence))
    if motion_reference is not None:fields['boot_source_flow_sha256']=_sha256(motion_reference.with_suffix('')/'source_motion.npz')
    write_packet(dest,**fields)
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'partial_boot_fit',native_counts=counts,path=str(dest),sha256=_sha256(dest),parent=_sha256(path))
    return dest


def lower_outline_distance(local,projected,points):
    """Distance to projected exterior segments, clipped at the exposed height."""
    hull=cv2.convexHull(projected.astype('f'),returnPoints=False).ravel()
    start=[];end=[];limit=local[0,1]+.34*(local[4,1]-local[0,1])
    for a,b in zip(hull,np.roll(hull,-1)):
        ha,hb=local[[a,b],1]
        if min(ha,hb)>limit:continue
        u,v=projected[[a,b]]
        if max(ha,hb)>limit:
            cut=u+(v-u)*(limit-ha)/(hb-ha)
            if ha>limit:u=cut
            else:v=cut
        start.append(u);end.append(v)
    d=np.asarray(end)-start;v=np.asarray(points)[:,None]-start
    t=np.clip((v*d).sum(-1)/np.maximum((d*d).sum(-1),1e-8),0,1)
    return np.linalg.norm(v-t[:,:,None]*d,axis=-1).min(1)


def shell_material_shift(local,material,frame,change):
    """Interpolate the native image displacement of a point on a rigid shell edge."""
    if not len(frame):return np.empty((0,2))
    pairs=np.array([(a,b) for a in range(14) for b in range(a+1,14)])
    edges=local[pairs[:,1]]-local[pairs[:,0]];start=local[pairs[:,0]]
    key,idx=np.unique(material.round(6),axis=0,return_inverse=True)
    disp=key[:,None]-start;alpha=np.clip((disp*edges).sum(2)/(edges*edges).sum(1),0,1)
    residue=np.linalg.norm(disp-alpha[:,:,None]*edges,axis=2);best=residue.argmin(1)
    if np.max(residue.min(1))>2e-6:raise ValueError('Unknown material coordinate')
    ab=pairs[best][idx];f=alpha[np.arange(len(key)),best][idx,None]
    return (1-f)*change[frame,ab[:,0]]+f*change[frame,ab[:,1]]


def review(reg,path,candidate,evidence,events):
    from .programme_world_player import dump
    rec,pts,shots,_,shell,old=shell_projection(reg,path)
    _,pts2,_,_,shell2,new=shell_projection(reg,candidate)
    np.testing.assert_array_equal(pts,pts2)
    # Both shells use the same named 14 stations. A changed last moves the
    # corresponding surface edges; each manual outline uses its own shoe.
    prof=json.loads(events.read_text(encoding='utf8'))['footwear_appearance']
    manual=[]
    for r in prof['exposed_outline_reads']:
        i=np.searchsorted(pts,round(r['t']*12800));s=int(r['side']=='right')
        before,after=[lower_outline_distance(local[s],x[i,s],r['outline']).tolist()
                      for local,x in ((shell,old),(shell2,new))]
        manual.append(dict(**r,before_px=before,after_px=after))
    def dist(x):
        return dict(n=len(x),median=float(np.median(x)),p90=float(np.percentile(x,90)),max=float(np.max(x)))
    def pair(pre,post):return dict(before=dist(pre),after=dist(post))
    checks=[r for r in manual if r['role']=='check']
    manual_summary=pair(np.concatenate([r['before_px'] for r in checks]),np.concatenate([r['after_px'] for r in checks]))
    with np.load(evidence) as z:
        if str(z['parameter_sha256'])!=_sha256(path) or str(z['events_sha256'])!=_sha256(events):raise ValueError('Wrong half-boot evidence')
        w=z['weight'];m=z['manual'];held=z['hold'];material=z['material'];off=z['offset'];normal=z['normal']
        measured_pixels=z['uv']+off[...,None]*normal
    auto=[];scanned=[];outlines=[[],[]]
    for s in (0,1):
        used=(w[:,s]>0)&~m[:,s];ff,ss=np.where(used&held[:,s])
        scanned.append(dict(foot_exposures=int(used.any(1).sum()),reserved_foot_exposures=int((used&held[:,s]).any(1).sum()),
                            fitted_samples=int((used&~held[:,s]).sum()),reserved_samples=len(ff)))
        # Each material was sampled at a known position on an edge of the
        # complete rigid shell. Recover its corresponding projected vertex pair.
        shift=shell_material_shift(shell[s],material[ff,s,ss],ff,new[:,s]-old[:,s])
        observed=off[ff,s,ss];auto.append((abs(observed),abs((normal[ff,s,ss]*shift).sum(1)-observed)))
        # A silhouette read can change its material correspondence as a larger
        # toe box rotates into view. Also measure the actual exterior at the
        # same source pixels, without assigning the old shell's material IDs.
        for frame in np.unique(ff):
            pixels=measured_pixels[frame,s,ss[ff==frame]]
            for values,local,projection in zip(outlines,(shell,shell2),(old,new)):
                values.extend(lower_outline_distance(local[s],projection[frame,s],pixels))
    dest=candidate.with_suffix('')/'exposed_boot_review.json';dest.parent.mkdir(exist_ok=True)
    result=dict(parameter_sha256=_sha256(candidate),reference_sha256=_sha256(path),source_sha256=rec['source']['sha256'],
                coverage=prof['coverage'],events_sha256=_sha256(events),evidence=str(evidence),evidence_sha256=_sha256(evidence),
                source_time_range_s=[float(pts[0]/12800),float(pts[-1]/12800)],native_exposures=len(pts),
                native_foot_exposures=scanned,manual_outline=manual,manual_heldout_px=manual_summary,
                photo_heldout_normal_px=pair(np.concatenate([x[0] for x in auto]),np.concatenate([x[1] for x in auto])),
                photo_heldout_outline_distance_px=pair(*outlines))
    dump(dest,result)
    return result


if __name__=='__main__':
    import argparse
    from pathlib import Path
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('registration','out','parent','events'):cli.add_argument(key,type=Path)
    cli.add_argument('version');cli.add_argument('--evidence',type=Path);cli.add_argument('--motion-reference',type=Path)
    args=cli.parse_args()
    reads=args.evidence or measure(args.registration,args.out,args.parent,args.events)
    q=fit(args.registration,args.out,args.parent,args.events,reads,args.version,motion_reference=args.motion_reference)
    review(args.registration,args.parent,q,reads,args.events)
