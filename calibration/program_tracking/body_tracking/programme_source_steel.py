"""Read native steel ridges in oriented searches around reprojected rigid blades."""
import cv2
import numpy as np
from scipy.ndimage import median_filter

from .action_clip_input import _official_frames,_sha256
from .programme_seed import read_binding,write_packet,log


def observation(grey, rail, other, ankle):
    tail,mid,tip=rail
    vector=tip-tail
    length=np.linalg.norm(vector)
    if length<13 or np.linalg.norm(mid-other)<.46*length:
        return None
    if (rail[:,0]<3).any() or (rail[:,0]>1916).any() or (rail[:,1]<3).any() or (rail[:,1]>1076).any():
        return None
    tangent=vector/length;normal=np.array([-tangent[1],tangent[0]])
    if (mid-ankle)@normal<0:normal=-normal
    radius=np.clip(length*.19,5,23)
    offsets=np.linspace(-radius,radius,23)
    slope=np.linspace(-.22,.22,7)
    u=np.linspace(.12,.88,17)
    curve=np.stack([np.interp(u,[0,.5,1],axis) for axis in rail.T],1)
    along=(u-.5)*length
    trial=curve[None,None]+(offsets[None,:,None]+slope[:,None,None]*along)[...,None]*normal
    width=np.clip(length*.023,1.1,3.1)
    bands=np.array([-2.8,-1,0,1,2.8])*width
    coords=trial[:,:,:,None,:]+bands[None,None,None,:,None]*normal
    data=cv2.remap(grey,coords[...,0].reshape(-1,85).astype('float32'),coords[...,1].reshape(-1,85).astype('float32'),
                   cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(*trial.shape[:3],5).astype(float)
    inside,near,center,far,outside=data.transpose(3,0,1,2)
    # Both dark steel and silver speculars occur on ice. Require a spatially
    # coherent stripe distinct from pixels on both sides. A broad boot edge alone has low response.
    dark=np.minimum(inside-center,outside-center)*.65+.35*((inside+outside)*.5-center)
    light=np.minimum(center-inside,center-outside)*.65+.35*(center-(inside+outside)*.5)
    dark=np.minimum(dark,50);light=np.minimum(light,50)
    def score(x):return np.median(x,axis=2)*.55+np.quantile(x,.28,axis=2)*.27+np.mean(x,axis=2)*.18
    evidence=np.maximum(score(dark),.80*score(light))
    rating=evidence-2.8*(offsets/radius)**2-1.8*(slope[:,None]/.22)**2
    a,b=np.unravel_index(rating.argmax(),rating.shape)
    if evidence[a,b]<5 or rating[a,b]-np.median(rating)<2.8:return None
    return offsets[b],slope[a],min(1.,evidence[a,b]/23),normal,length


def run(reg,out,path):
    rec,clock,offsets,names=read_binding(reg);curves=np.zeros((len(clock),2,5,2));w=np.zeros((len(clock),2))
    cv2.setNumThreads(1)
    for name,lo,hi in zip(names,offsets[:-1],offsets[1:]):
        pts=clock[lo:hi]
        with np.load(path.with_suffix('')/(name+'.npz')) as z:
            np.testing.assert_array_equal(pts,z['pts']);pred=z['skate6_uv'][:,:,3:];ank=z['joint55_uv'][:,[7,8]]
        opts=np.zeros((len(pts),2,6))
        for i,(stamp,image) in enumerate(_official_frames(rec['source']['path'],pts)):
            if stamp!=pts[i]:raise ValueError('Source steel clock mismatch')
            grey=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            for foot in (0,1):
                found=observation(grey,pred[i,foot],pred[i,1-foot,1],ank[i,foot])
                if found is not None:
                    d,s,q,n,L=found;opts[i,foot]=[d,s,q,*n,L]
        for foot in (0,1):
            vals=opts[:,foot];offset,slope,quality,nx,ny,length=vals.T
            valid=quality>0
            if not valid.any():continue
            other=np.arange(len(pts));vf=np.flatnonzero(valid)
            # Suppress an isolated glint that does not track the same steel in
            # nearby original exposures. Keep the selected native positions.
            d0=median_filter(np.interp(other,vf,offset[valid]),5,mode='nearest')
            s0=median_filter(np.interp(other,vf,slope[valid]),5,mode='nearest')
            quality=quality*np.exp(-.5*((offset-d0)/(2.8+.045*length))**2-.5*((slope-s0)/.14)**2)
            w[lo:hi,foot]=np.where(quality>.16,quality,0)
            for i in vf:
                u=np.linspace(.16,.84,5);original=pred[i,foot]
                points=np.stack([np.interp(u,[0,.5,1],v) for v in original.T],1)
                curves[lo+i,foot]=points+(offset[i]+slope[i]*(u-.5)*length[i])[:,None]*[nx[i],ny[i]]
        log(out,'source_steel_profile',shot=name,detected=int(np.count_nonzero(w[lo:hi])))
    write_packet(path.with_suffix('')/'source_steel.npz',pts=clock,curve=curves,quality=w,
                 parameter_sha256=_sha256(path),source_sha256=rec['source']['sha256'])


def fragments(reg,out,path):
    """Compete for distinct native line segments on two partially overlapping skates."""
    rec,clock,offsets,names=read_binding(reg);curve=np.zeros((len(clock),2,5,2));quality=np.zeros((len(clock),2))
    detector=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD);cv2.setNumThreads(1)
    for name,lo,hi in zip(names,offsets[:-1],offsets[1:]):
        with np.load(path.with_suffix('')/(name+'.npz')) as z:boots=z['skate6_uv'];pts=z['pts']
        np.testing.assert_array_equal(pts,clock[lo:hi]);choices=[[],[]]
        for i,(pt,img) in enumerate(_official_frames(rec['source']['path'],pts)):
            for f in (0,1):
                boot=boots[i,f];rail=boot[3:];centre=rail[1];toeheel=(boot[1]+boot[2])/2
                fore=rail[2]-rail[0];length=float(np.linalg.norm(fore))
                extent=np.clip(max(length,1.1*np.linalg.norm(boot[0]-centre)),12,230)
                lower=np.floor(centre-[extent*.84,extent*.84]).clip([0,0],[1919,1079]).astype(int)
                upper=np.ceil(centre+[extent*.84,extent*.84]).clip([0,0],[1919,1079]).astype(int)
                empty=(np.zeros((2,2)),0.,np.zeros(4))
                if min(upper-lower)<12 or length<10:
                    choices[f].append([empty]);continue
                roi=cv2.cvtColor(img[lower[1]:upper[1]+1,lower[0]:upper[0]+1],cv2.COLOR_BGR2GRAY)
                found=detector.detect(roi)[0]
                if found is None:choices[f].append([empty]);continue
                lines=found.reshape(-1,2,2)+lower
                delta=lines[:,1]-lines[:,0];size=np.linalg.norm(delta,axis=1)
                axis=fore/max(length,.1);n=np.array([-axis[1],axis[0]])
                if n@(centre-boot[0])<0:n=-n
                mid=lines.mean(1);d=mid-centre
                lin=delta/size[:,None].clip(.01);cos=(lin@axis)
                distance=abs(d@n);along=abs(d@axis)
                ok=(abs(cos)>.53)&(distance<.42*extent)&(along<.65*extent)&(size>max(5,extent*.085))&(size<1.65*extent)
                if not ok.any():choices[f].append([empty]);continue
                lin=lin[ok];lines=lines[ok];size=size[ok];mid=mid[ok];cos=cos[ok];distance=distance[ok];along=along[ok]
                lin*=np.where(cos<0,-1,1)[:,None]
                signed=np.stack((-lin[:,1],lin[:,0]),1);signed*=np.where((signed*n).sum(1)<0,-1,1)[:,None]
                # Prefer material outside the sole, with locally quiet background
                # beyond its outer edge. A shoe-surface seam has texture on both sides.
                sample=lines[:,:1]+(lines[:,1:]-lines[:,:1])*np.linspace(.14,.86,7)[None,:,None]
                band=np.clip(extent*.026,1.5,3.4)
                coords=sample[:,:,None,:]-lower+signed[:,None,None,:]*(np.array([-3,-1,0,1,3,5])*band)[None,None,:,None]
                gray=cv2.remap(roi,coords[...,0].reshape(-1,42).astype('float32'),coords[...,1].reshape(-1,42).astype('float32'),
                               cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,7,6).astype(float)
                contrast=np.median(np.ptp(gray[:,:,:5],axis=2),axis=1)
                quiet=np.median(abs(gray[:,:,4]-gray[:,:,5]),axis=1)
                outside=(mid-toeheel)@n
                score=(.52*np.minimum(size/extent,.80)+.62*np.minimum(contrast/30,1.5)
                       -.36*np.minimum(quiet/18,1.8)+.55*np.clip(outside/(.18*extent),-1.5,1.1)
                       -.48*distance/(.32*extent)-.22*along/(.5*extent)-.40*(1-abs(cos)))
                # A segment clearly attached to the other shoe has its own owner.
                other=boots[i,1-f,3:];dd=other[2]-other[0]
                alpha=((mid-other[0])@dd)/(dd@dd+.01)
                away=np.linalg.norm(mid-(other[0]+alpha.clip(0,1)[:,None]*dd),axis=1)
                score-=1.3*np.clip((distance-away)/(.18*extent),0,1)
                records=[empty]
                for k in np.argsort(score)[-6:]:
                    if score[k]<.22:continue
                    segment=lines[k] if cos[k]>=0 else lines[k,::-1]
                    records.append((segment,score[k]-.64,np.r_[(mid[k]-centre)/extent,lin[k]]))
                choices[f].append(records)
        for f in (0,1):
            tables=choices[f];scores=np.array([x[1] for x in tables[0]]);history=[]
            for before,now in zip(tables[:-1],tables[1:]):
                a=np.stack([x[2] for x in before]);b=np.stack([x[2] for x in now])
                trans=np.linalg.norm(a[:,None,:2]-b[None,:,:2],axis=-1)*2.3+(1-np.abs(a[:,None,2:]*b[None,:,2:]).sum(2).clip(0,1))*.45
                trans[0,:]=.30;trans[:,0]=.30;trans[0,0]=0
                values=scores[:,None]-trans;history.append(values.argmax(0));scores=values.max(0)+[x[1] for x in now]
            k=int(scores.argmax());route=[k]
            for h in history[::-1]:k=int(h[k]);route.append(k)
            for i,k in enumerate(reversed(route)):
                if not k:continue
                segment,score,_=tables[i][k];quality[lo+i,f]=np.clip((score+.18)/.85,0,1)
                curve[lo+i,f]=np.linspace(segment[0],segment[-1],5)
        # Shared or crossing steel: only the uniquely supported visible part can be used.
        both=np.flatnonzero(quality[lo:hi].min(1)>0)
        for i in both:
            a,b=curve[lo+i];dist=np.linalg.norm(a[:,None]-b[None,:],axis=2)
            if max(np.median(dist.min(0)),np.median(dist.min(1)))<4:
                quality[lo+i,np.argmin(quality[lo+i])]=0
        log(out,'partial_visible_rail',shot=name,observations=int((quality[lo:hi]>0).sum()))
    write_packet(path.with_suffix('')/'source_fragments.npz',pts=clock,curve=curve,quality=quality,
                 parameter_sha256=_sha256(path),source_sha256=rec['source']['sha256'])


def boot_flow(reg,out,path):
    """Read the consecutive 2D motion of visible boot texture inside the source mask."""
    rec,clock,offsets,names=read_binding(reg);n=len(clock);cv2.setNumThreads(1)
    affine=np.zeros((n,2,2,3),np.float64);quality=np.zeros((n,2))
    identity=np.eye(2,3);affine[:]=identity
    for name,lo,hi in zip(names,offsets[:-1],offsets[1:]):
        with np.load(path.with_suffix('')/(name+'.npz')) as z:boots=z['skate6_uv'];pts=z['pts']
        with np.load(out/'subject_review'/(name+'_wide_mask.npz')) as z:masks=z['mask_bits'];rois=z['roi']
        previous=None
        for i,(stamp,im) in enumerate(_official_frames(rec['source']['path'],pts)):
            grey=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            if i:
                for foot in (0,1):
                    corners=prior_points[foot]
                    if corners is None or len(corners)<5:continue
                    opts=dict(winSize=(21,21),maxLevel=3,criteria=(3,20,.03))
                    nxt,ok,_=cv2.calcOpticalFlowPyrLK(previous,grey,corners,None,**opts)
                    back,valid,_=cv2.calcOpticalFlowPyrLK(grey,previous,nxt,None,**opts)
                    good=(ok[:,0]>0)&(valid[:,0]>0)&(np.linalg.norm(back-corners,axis=2)[:,0]<.95)
                    if good.sum()<5:continue
                    A,inliers=cv2.estimateAffinePartial2D(corners[good],nxt[good],method=cv2.RANSAC,ransacReprojThreshold=1.8)
                    if A is None or inliers.sum()<5 or inliers.mean()<.6:continue
                    if not .78<np.linalg.norm(A[:,:2],axis=0).mean()<1.28:continue
                    points=corners[good][inliers[:,0]>0,0]
                    if np.linalg.norm(np.ptp(points,axis=0))<8:continue
                    affine[lo+i-1,foot]=A;quality[lo+i-1,foot]=float(inliers.mean())*np.clip(len(points)/12,0,1)
            prior_points=[]
            mask=np.unpackbits(masks[i],axis=-1);roi=rois[i]
            for f in (0,1):
                q=boots[i,f];other=boots[i,1-f];low=np.floor(q.min(0)-7).clip([0,0],[1919,1079]).astype(int)
                hi_xy=np.ceil(q.max(0)+7).clip([0,0],[1919,1079]).astype(int);x,y=low
                if min(hi_xy-low)<7:prior_points.append(None);continue
                xx,yy=np.meshgrid(np.arange(x,hi_xy[0]+1),np.arange(y,hi_xy[1]+1))
                uv=np.stack((xx,yy),axis=-1);coord=np.rint((uv-roi[:2])*len(mask)/roi[2]).astype(int)
                ok=((coord>=0)&(coord<len(mask))).all(2);coord=coord.clip(0,len(mask)-1)
                fg=mask[coord[:,:,1],coord[:,:,0]]*ok
                inside=np.zeros_like(fg,np.uint8);cv2.fillConvexPoly(inside,cv2.convexHull(np.rint(q-low).astype(np.int32)),1)
                inside=cv2.dilate(inside,np.ones((7,7),np.uint8))*fg
                # Ambiguous texture on the other shoe is excluded before tracking.
                cv2.fillConvexPoly(inside,cv2.convexHull(np.rint(other-low).astype(np.int32)),0)
                patch=grey[y:hi_xy[1]+1,x:hi_xy[0]+1]
                corners=cv2.goodFeaturesToTrack(patch,30,.012,3,mask=np.ascontiguousarray(inside,dtype=np.uint8))
                if corners is not None:corners=corners+low.astype(np.float32)
                prior_points.append(corners)
            previous=grey
        log(out,'native_boot_displacement',shot=name,tracked_pairs=int(np.count_nonzero(quality[lo:hi])))
    write_packet(path.with_suffix('')/'source_boot_flow.npz',pts=clock,affine=affine,quality=quality,
                 parameter_sha256=_sha256(path),source_sha256=rec['source']['sha256'])

def registered_web(packet, frac):
    """Measure the mid-web directly on a shared, ankle-local runner mesh.

    Older rigid fits can carry the complete solid without the template
    parameters. Check bilateral agreement before pooling the two sides.
    """
    faces = packet["skate_mesh_faces"]
    idx = np.unique(faces[packet["skate_mesh_parts"] == "steel_runner"])
    if not idx.size:
        raise ValueError("No registered steel runner")
    boot = packet["shoe_mount_basis"]
    origin = packet["shoe_anchor_local_m"][:, None]
    runner = packet["skate_mesh_local_m"][:, idx] @ boot + origin
    edge = packet["skate_edge_local_m"].mean(1) @ boot + origin
    if not np.allclose(edge[0], edge[1], atol=.0001):
        raise ValueError("Bilateral web sampling needs matching runner geometry")
    mids, widths, heights = [], [], []
    for xyz, arc in zip(runner, edge):
        x, y, z = arc.T
        if (np.diff(x) <= 0).any():
            raise ValueError("Expected a heel-to-toe rocker")
        rise = xyz[:, 2] - np.interp(xyz[:, 0], x, z)
        height = np.median(rise[rise > .6 * rise.max()])
        sample = x[0] + (x[-1] - x[0]) * np.asarray(frac)
        mids.append(np.stack([sample, np.interp(sample, x, y),
                              np.interp(sample, x, z) + height / 2], axis=-1))
        widths.append(np.ptp(xyz[:, 1]))
        heights.append(height)
    if (not np.isfinite(mids).all() or min(widths + heights) <= 0 or
            max(np.ptp(widths), np.ptp(heights)) > .0002):
        raise ValueError("Missing or inconsistent registered web section")
    return np.mean(mids, axis=0), np.mean(widths), np.mean(heights)


def section_basis(track, packet, joints, rotations, data, pitch=.0034):
    """Map blade-centred physical sections to the original sensor, retaining foreshortening."""
    from .programme_filmed_boot_fit import optical_batch
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Expected positive pixel pitch")
    h, i, row = data["foot"], data["state"], data["row"]
    if not np.array_equal(track.pts[row], data["pts"]) or not np.array_equal(
            track.motion_axis().row_to_state[row], i):
        raise ValueError("Mismatched shoe exposure clock")
    R = rotations[i, h+7] @ packet["shoe_mount_basis"][h]
    root = joints[i, h+7] - (R @ packet["shoe_anchor_local_m"][h, :, None])[..., 0]
    cam = track.c[row]
    mid = registered_web(packet, [.5])[0][0]
    sample = root[:, None] + (mid + np.array([[0., 0., 0.], [.035, 0., 0.], [0., 0., .035]])) @ R.transpose(0,2,1)
    p = optical_batch(cam, sample)
    normal = cam[:, :3]-sample[:, 0]
    local = (normal[:, None] @ R)[:, 0]
    radius = np.linalg.norm(normal, axis=1)
    local /= radius[:, None]
    local[:, 1] = abs(local[:, 1])
    up = p[:, 2]-p[:, 0]
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1.e-9)
    right = up[:, [1, 0]] * [-1, 1]
    right *= np.where(((p[:, 1]-p[:, 0])*right).sum(1)<0., -1., 1.)[:, None]
    transform = np.stack((right, -up), axis=2)*(cam[:, 6]*pitch/radius)[:, None, None]
    return p[:, 0], transform, local


def match_boot_sections(images, view, states, side, permitted):
    """Look for translation and differential motion of the two ends.

    All patches have the same metric sampling, shoe up and toe right.
    Build robust templates by aspect across each recording. A common
    shift is not an identifiable change to absolute boot dimensions.
    """
    import cv2
    n = len(view)
    if (images.shape != (n,132,144,3) or view.shape != (n,3)
            or not np.isfinite(view).all() or states.shape != (n,)
            or side.shape != (n,) or not np.isin(side, (0,1)).all()
            or permitted.shape != (n,) or permitted.dtype.kind != "b"):
        raise ValueError("Incorrect shoe section shape")
    # High-pass luma, silhouette against ice and shin, local ridge energy.
    def describe(rgb):
        y = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype('f')
        cloud = cv2.GaussianBlur(y,(0,0),1.0)
        broad = cv2.GaussianBlur(y,(0,0),7.)
        hp = cloud-broad
        grad = cv2.GaussianBlur(abs(y-broad),(0,0),1.2)
        white = np.minimum(rgb[:,:,0],rgb[:,:,1]).astype('f')
        w = cv2.GaussianBlur(np.clip((white-195.)/40.,-1.,1.),(0,0),1.4)
        return np.stack([np.tanh(hp/23.),(w-.15)*.43, .95*np.tanh(grad/20.)-.25],-1)
    yaw = np.arctan2(view[:,0],view[:,1])
    elev = np.arcsin(view[:,2].clip(-1,1))
    bands = np.rint(np.stack((yaw,elev),-1)*180./np.pi/[7,6]).astype(int)
    groups, assignment = np.unique(bands,axis=0,return_inverse=True)
    layers = np.empty((n,132,144,3),np.int8)
    for k in range(n):
        layers[k] = np.rint(describe(images[k])*120.)
    fit = np.zeros((n,4,6),np.float32)
    near = np.full((n,2),np.inf,np.float32)
    rng = np.random.default_rng(130)
    for b in range(len(groups)):
        members = np.flatnonzero(assignment==b)
        center = view[members].mean(0)
        dist = np.linalg.norm(view-center,axis=1)
        # Do not let one long straight glide define its own reference.
        sample = np.flatnonzero(permitted)
        ordered = sample[np.argsort(dist[sample]+rng.uniform(0,.060,len(sample)))]
        ranks = np.unique(states[ordered]//12,return_index=True)[1]
        chosen = ordered[np.sort(ranks)[:41]]
        if len(chosen)<7:
            continue
        near[members] = np.percentile(dist[chosen],[50,90])
        ref = layers[chosen].astype('f')
        ref = .50*np.median(ref,axis=0)+.50*ref.mean(axis=0)
        ref = cv2.GaussianBlur(ref,(0,0),.75)
        # Lower band, then independent rear, front and upper patches.
        templates=[]
        for x,y,w,h in [(29,43,87,58),(28,59,44,42),(73,59,44,42),(34,32,67,46)]:
            templates.append((x,y,w,h,ref[y:y+h,x:x+w].copy()))
        for k in members:
            im = layers[k].astype('f')
            for z,(x,y,w,h,temp) in enumerate(templates):
                radius = 24 if z==0 else 19
                region = im[y-radius:y+h+radius,x-radius:x+w+radius]
                match = cv2.matchTemplate(region,temp,cv2.TM_CCOEFF_NORMED)
                seed = np.array([0.,0.] if z==0 else fit[k,0,:2])
                seed = seed.clip(-radius+2,radius-2)
                gy,gx = np.ogrid[-radius:radius+1,-radius:radius+1]
                loss = ((gx-seed[0])**2+(gy-seed[1])**2)*(.00019 if z==0 else .00054)
                iy,ix = np.unravel_index((match-loss).argmax(),match.shape)
                away = (gx+radius-ix)**2+(gy+radius-iy)**2>7**2
                margin = match[iy,ix]-match[away].max()
                def refine(a,b,c):
                    return float(np.clip(.5*(c-a)/max(2*b-a-c,1.e-5),-.5,.5))
                offx = refine(*match[iy,ix-1:ix+2]) if 0<ix<2*radius else 0.
                offy = refine(*match[iy-1:iy+2,ix]) if 0<iy<2*radius else 0.
                fit[k,z] = (ix+offx-radius,iy+offy-radius,match[iy,ix],margin,match[radius,radius],match.std())
    return fit,near


def score_boot_sections(registration, sections, shank_residual, shank_valid, shank_normal,
                        *, image_size):
    """Separate an along-runner displacement from a transverse ridge match.

    Each row describes one foot in one camera exposure. The registration
    transform maps metric patch pixels to sensor pixels. Profile offsets
    are millimetres, positive away from the boot. Shank residuals use
    predicted minus observed, in sensor pixels. Keep unsupported candidates
    for inspection, with zero weight on each unobservable component.
    """
    for key in ("source", "camera", "parameter"):
        other = "parent" if key == "parameter" else key
        if not np.array_equal(registration[key], sections[other]):
            raise ValueError("Mismatched boot and runner inputs")
    fit = registration["fit"]
    n = len(fit)
    points = sections["uv"]
    ridges = sections["hypotheses"]
    scale = sections["scale"] * .001
    width, height = image_size
    if (fit.shape != (n, 4, 6) or registration["transform"].shape != (n, 2, 2)
            or registration["center"].shape != (n, 2) or registration["view"].shape != (n, 3)
            or registration["spacing"].shape != (n,) or registration["near"].shape != (n, 2)
            or points.ndim != 3 or points.shape[0] != n or points.shape[-1] != 2
            or points.shape[1] < 2 or sections["normal"].shape != points.shape
            or ridges.ndim != 3 or ridges.shape[0] != n or not ridges.shape[1] or ridges.shape[2] < 4
            or sections["vertical"].shape != (n,) or scale.shape != (n,)
            or not np.isfinite(scale).all() or np.any(scale <= 0) or min(width, height) <= 0
            or shank_residual.shape != (n,) or shank_valid.shape != (n,)
            or shank_valid.dtype.kind != 'b' or shank_normal.shape != (n, 2)):
        raise ValueError("Misaligned shoe sections or invalid scale")

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-6)

    center = registration["center"]
    visible = ((center[:,0] > 0) & (center[:,0] < width)
               & (center[:,1] > 0) & (center[:,1] < height))
    view, spacing = registration["view"], registration["spacing"]
    offsets = fit[:, :, :2]
    translation = np.einsum("n...i,nji->n...j", offsets, registration["transform"])
    disagreement = np.linalg.norm(offsets[:,1:]-offsets[:,:1], axis=-1)
    direct = unit(points[:,-1] - points[:,0])
    outward = unit(sections["normal"].mean(1))
    tangent = (translation * direct[:,None]).sum(-1)
    normal = (translation * outward[:,None]).sum(-1)
    shift = (translation[:,0] * shank_normal).sum(-1)
    error = abs(shift + shank_residual)
    agrees = shank_valid & (error < np.maximum(5., .52*abs(shank_residual)))
    conflicts = shank_valid & (error > abs(shank_residual) + 6.)

    # A plate or the edge of a sole can have greater contrast than steel.
    # Compare each ridge to the displacement inferred from the entire boot.
    expected = normal[:,0] / scale
    dy = ridges[:,:,0] - expected[:,None]
    evidence = ridges[:,:,2] + .23*ridges[:,:,3]
    score = evidence - .0023*abs(dy) - .0046*np.maximum(0., -dy-17.) + .12*(abs(dy) < 15.)
    best = np.argmax(score, axis=1)
    peak = ridges[np.arange(n), best]
    mm, confidence = peak[:,0], peak[:,2]
    vertical = sections["vertical"]
    web = ((confidence > .21) & (abs(mm-expected) < 17.)
           & (vertical > .44) & (view[:,1] > .39))
    plate = ((mm-expected < -20.) & (mm-expected > -66.)
             & (vertical > .59) & (confidence > .19))

    top = fit[:,0]
    distinct = (spacing > 66.) | ((spacing > 40.) & agrees & (top[:,3] > .064))
    valid = (visible & distinct & (top[:,2] > .395) & (top[:,3] > .012)
             & (top[:,2]-top[:,4] > .008) & (registration["near"][:,0] < .23))
    quality = np.clip((top[:,2]-.34)*4, .05, 1.) * np.clip((top[:,3]+.015)*11, .08, 1.)
    together = (np.median(disagreement, axis=1) < 6.) & (abs(tangent[:,1]-tangent[:,2]) < 9.)
    isolated = (spacing > 98.) & (top[:,3] > .107) & (disagreement.max(1) < 5.)
    along = (valid & together & ~conflicts & (abs(tangent[:,0]) > .8) & (view[:,1] > .26)
             & (agrees | (web & (top[:,3] > .086)) | isolated))
    across = (valid & ~conflicts & web & (together | (disagreement.min(1) < 2.4))
              & (abs(expected) > 2.))
    delta = normal[:,0]*.48 + mm*scale*.52
    wt = np.where(along, quality*(1. + .75*agrees), 0.)
    wy = np.where(across, quality*np.clip(2.*confidence, .4, 1.), 0.)
    rank = np.linalg.norm(np.stack([tangent[:,0]*np.sqrt(wt), delta*np.sqrt(wy)], axis=-1), axis=-1)
    return dict(tangent=tangent, normal=normal, direct=direct, outward=outward,
                valid=valid, usable=visible, distinct=distinct, wt=wt, wy=wy, delta=delta,
                rank=rank, shank=shank_residual, shank_valid=shank_valid, agree=agrees,
                ridge=best, offset=mm, plate=plate, mm_per_px=1./scale, confidence=confidence)


def mounted_sections(track, packet, frames, first_frame, *, stations=19, step=.5, half=38.):
    """Sample raw transverse profiles of a mounted blade on each exposure.

    The sampling anchor is a pose, the input to the ridge detector is BGR.
    It needs to work with a gloved hand, a bare hand or a skirt crossing
    only one part of a lifted blade. Retain profiles including failures.
    Positive offset points away from the shoe. Depth is never observed here.
    """
    import json
    from .programme_filmed_boot_fit import filmed_parameters, web_samples, optical_batch
    from .programme_world_motion import ProgrammeMotion

    m = ProgrammeMotion.from_exposures(track,packet)
    state = m(m.times)
    rows = np.repeat(m.motion_axis.sample_rows,2)
    side = np.tile([0,1],len(rows)//2)
    t = m.motion_axis.row_to_state[rows]
    B = state['rotations'][t,7+side] @ packet['shoe_mount_basis'][side]
    anchor = packet['shoe_anchor_local_m'][side]
    origin = state['joints'][t,7+side] - (B@anchor[:,:,None])[:,:,0]
    frac = np.linspace(.035,.965,stations)
    if 'assembly_registration_json' in packet:
        p = filmed_parameters(json.loads(str(packet['assembly_registration_json'])))
        positions = web_samples(p,frac)
        width, depth = p.blade_width_m, p.blade_web_height_m
    else:
        positions, width, depth = registered_web(packet, frac)
    offsets = np.array([[0,0,0],[0,width,0],[0,0,depth]])
    marks = (positions[:,None]+offsets).reshape(-1,3)
    xyz = origin[:,None]+marks @ B.transpose(0,2,1)
    cam = track.c[rows]
    uv = optical_batch(cam,xyz).reshape(len(rows),stations,3,2)
    mid = uv[:,:,0]
    delta = np.gradient(mid,axis=1)
    tangent = delta/np.maximum(np.linalg.norm(delta,axis=-1,keepdims=True),1e-6)
    normal = tangent[:,:,[1,0]]*[-1,1]
    nz = ((uv[:,:,2]-mid)*normal).sum(-1)
    ny = ((uv[:,:,1]-mid)*normal).sum(-1)
    normal *= np.where(nz.mean(1)<0,1.,-1.)[:,None,None]
    width = abs(nz)+abs(ny)
    axis = mid[:,-1]-mid[:,0]
    length = np.linalg.norm(axis,axis=1)/np.ptp(frac)
    scale = cam[:,6]/np.maximum(np.linalg.norm(cam[:,:3]-origin,axis=1),.01)
    view = ((cam[:,:3]-origin)*B[:,:,1]).sum(1)*scale/cam[:,6]
    height = xyz[:,::3,2].min(1)
    offset = np.arange(-half,half+.5*step,step)
    idx = track.frame[rows]-int(first_frame)
    if np.min(idx)<0 or np.max(idx)>=len(frames):
        raise ValueError('Source exposures fall outside frame buffer')
    shape = np.array(frames.shape[1:3][::-1])
    valid = (length>20)&(abs(view)>.18)&np.any(((mid>2)&(mid<shape-2)).all(2),1)
    which = np.flatnonzero(valid)
    profile = np.zeros((len(which),stations,len(offset),3),np.uint8)
    inside = np.zeros(profile.shape[:-1],bool)
    for n,j in enumerate(which):
        x = mid[j,:,None]+offset[None,:,None]*normal[j,:,None]
        inside[n] = ((x>1)&(x<shape-2)).all(2)
        profile[n] = cv2.remap(frames[idx[j]],x.astype('f'),None,cv2.INTER_LINEAR)
    r = rows[valid]
    return dict(frame=track.frame[r],pts=track.pts[r],shot=track.shot[r],
                motion_ns=m.motion_axis.time_ns[t[valid]],row=r,foot=side[valid],frac=frac,
                position=positions,predicted=mid[valid],normal=normal[valid],width=width[valid],
                length=length[valid],scale=scale[valid],face=view[valid],height=height[valid],
                offset=offset,profile=profile,inside=inside,considered_row=rows,
                considered_side=side,usable=valid,assembly_sha256=packet['assembly_sha256'],
                source_sha256=packet['source_sha256'],camera_sha256=packet['camera_sha256'])


def layered_web(profiles, *, step_mm=2., search_mm=64., tilt_mm=40., web_mm=12.):
    """Find a ridge *below* a mounting plate in ankle-normalised grey profiles.

    Exposures x stations x depth, from heel to toe and from boot to ice. Depth
    is centred on the expected runner, positive away from the boot. Use both
    contrast polarities. Keep alternate hypotheses and weak stations for review.
    Strong shoe soles often outscore a narrow runner without this joint search.
    """
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    a = np.asarray(profiles, np.float32)
    if a.ndim != 3 or a.shape[1] < 5 or a.shape[2] % 2 != 1:
        raise ValueError("Need an odd-depth profile and at least five blade stations")
    sizes = np.asarray([step_mm, search_mm, tilt_mm, web_mm], dtype=float)
    if not np.isfinite(sizes).all() or min(sizes) <= 0 or not np.isfinite(a).all():
        raise ValueError("Expected finite profiles and positive dimensions")
    n, m, h = a.shape
    ref = h // 2
    r = max(2, int(round(web_mm / step_mm)))
    shift = int(round(search_mm / step_mm))
    if shift + r >= ref:
        raise ValueError("Insufficient margin around web")
    positions = np.linspace(-.9, .9, m)
    slopes = np.linspace(-tilt_mm, tilt_mm, 2*int(np.ceil(tilt_mm/(2*step_mm)))+1) / step_mm
    centers = np.arange(-shift, shift+1)
    index = ref + np.rint(slopes[:, None, None] * positions + centers[:, None]).astype(int)
    valid = (index >= r) & (index < h-r)
    address = np.clip(index, r, h-1-r) + np.arange(m)*h
    out = np.zeros((n, 2, 4))
    peaks = np.zeros((n, 2, m))
    scores = np.zeros_like(peaks)
    for a0 in range(0, n, 96):
        sl = slice(a0, a0+96)
        im = gaussian_filter1d(a[sl], max(.6, 2.1/step_mm), axis=2)
        # Bright and dark metal. A plate above, a light gap between structural
        # posts, and low contrast below the runner help exclude ice reflections.
        above = np.roll(im, r, 2)
        below = np.roll(im, -r, 2)
        ridge = np.stack([np.minimum(im-above, im-below),
                          np.minimum(above-im, below-im)], axis=1).clip(0)
        evidence = np.tanh(ridge / 27.)
        peak = evidence.max(1)
        band = maximum_filter1d(peak, 2*r+1, axis=2, mode="nearest")
        def offset(x, amount):
            take = np.clip(np.arange(h)-int(round(amount/step_mm)), 0, h-1)
            return x[..., take]
        plate = offset(band, 34.)
        under = offset(band, -31.)
        shoe = offset(im, 48.)
        signal = (.87 + .36*plate - .26*under + .15*np.tanh((shoe-184.)/36.))
        p = evidence*signal[:, None]
        vote = p.reshape(len(im), 2, -1)[:, :, address]*valid
        strength = vote.mean(-1) - .035*(slopes[:, None]/max(abs(slopes)))**2
        arg = strength.reshape(len(im), 2, -1).argmax(-1)
        tilt, disp = np.divmod(arg, len(centers))
        rows, pol = np.indices(arg.shape)
        primary = strength[rows, pol, tilt, disp]
        far = abs(centers[None, None, :]-centers[disp, None]) > r
        alt = np.where(far, strength.max(2), -1.).max(2)
        out[sl] = np.stack([centers[disp]*step_mm, slopes[tilt]*step_mm,
                            primary, primary-alt], -1)
        # Recover subpixel observations without returning the fitted line
        # as if it were the set of individual image samples.
        depth = index[tilt, disp]
        window = (depth[..., None]+np.arange(-2, 3)).clip(0, h-1)
        basis = evidence[rows[:, :, None, None], pol[:, :, None, None],
                         np.arange(m)[None, None, :, None], window]
        mass = basis**2
        correction = ((window-depth[..., None])*mass).sum(-1)/mass.sum(-1).clip(1e-7)
        peaks[sl] = (depth+correction-ref)*step_mm
        scores[sl] = basis.max(-1) * valid[tilt, disp]
    return dict(hypotheses=out, peak_mm=peaks, response=scores)



def raised_web_observations(data, use):
    """Refine a steel ridge, including away from the ice or inside a grip.

    Extend the offset/slope search of observation() to projective rocker
    samples with measured web thickness. The winning line *selects* the
    ridge. Each station is located again in the actual transverse profile.
    Weak or one-sided responses remain in the diagnostics with zero weight.
    """
    from scipy.ndimage import gaussian_filter1d, uniform_filter1d
    frac, scale, axis = data['frac'], data['scale'], data['offset']
    length, width, face = data['length'], data['width'], data['face']
    step = axis[1]-axis[0]
    N,K = width.shape
    quality = np.zeros(N)
    distance = np.zeros_like(width)
    weight = np.zeros_like(width)
    choice = np.zeros((N,6))
    evidence = np.zeros((N,K,4))
    stations = np.arange(K)
    polars = np.array([1.,-1.])[:,None,None]
    for i in np.flatnonzero(use):
        px = width[i].mean()
        # Sample the projected mid-plane with two blur bandwidths.
        y = data['profile'][i] @ np.array([.114,.587,.299])
        y = gaussian_filter1d(y,max(.46,.12*px)/step,axis=1)
        scores = []
        for a in (.84,1.28):
            span = max(1,int(round((a*px+1.1)/step)))
            c = uniform_filter1d(y,max(1,int(.42*px/step)|1),axis=1)
            left = polars*(c-np.roll(c,span,axis=1))
            right = polars*(c-np.roll(c,-span,axis=1))
            shared = np.minimum(left,right)
            # Reject a single step in brightness. A hand or stanchion
            # limiting only the inner edge reduces confidence at this x.
            strength = .70*shared+.30*np.minimum(.5*(left+right),shared+12.)
            valid = data['inside'][i].copy()
            valid[:,:span+1] = valid[:,-span-1:] = False
            valid &= np.roll(data['inside'][i],span,axis=1)
            valid &= np.roll(data['inside'][i],-span,axis=1)
            scores.append(np.maximum(np.where(valid,strength,0),0.))
        response = np.maximum(scores[0],.74*scores[1])
        radius = np.clip(.043*scale[i],5.,21.)
        # The robust score counts spatially separate votes. Strong glare
        # at the point of a tooth cannot carry the fit by itself.
        offsets = np.arange(-np.floor(radius),np.floor(radius)+1.)
        slope = np.linspace(-.23,.23,13)
        d = offsets[None,:,None]+slope[:,None,None]*(frac-.5)*length[i]
        u = np.rint((d-axis[0])/step).astype(int).clip(1,len(axis)-2)
        pool = np.tanh(response/35.)
        m = pool[:,stations,u]
        total = m.mean(-1)
        central = m[...,K//3:-K//3].mean(-1)
        merit = .81*total+.19*central
        opt = merit-.067*(offsets/radius)**2-.03*(slope[:,None]/.23)**2
        pol,t,b = np.unravel_index(opt.argmax(),opt.shape)
        target = d[t,b]
        alt = (np.abs(d-target).mean(-1)>max(3.,.78*px))
        margin = opt[pol,t,b]-opt[:,alt].max()
        # Refine measured offsets around the dominant line, independently
        # for each station. Do not copy a Hough centre into missing data.
        a = response[pol]
        near = abs(axis-target[:,None])<np.clip(.73*px+1.,1.8,5.5)
        s = np.where(near,a,-1.)
        best = np.argmax(s,1)
        best = best.clip(1,len(axis)-2)
        x,y,z = [a[stations,best+j] for j in [-1,0,1]]
        u = ((z-x)*.5/np.maximum(2*y-x-z,.002)).clip(-.5,.5)
        distance[i] = axis[best]+step*u
        e = abs(distance[i]-target)
        resolved = (y>=6.) & (e<min(4.,max(1.85,.64*px))) & (y>=x) & (y>=z)
        covering = np.ptp(frac[resolved]) if resolved.any() else 0.
        choice[i] = [1-2*pol,offsets[b],slope[t],merit[pol,t,b],margin,covering]
        evidence[i] = np.stack([y,target,e,resolved],1)
        if resolved.sum()<5 or covering<.34 or abs(offsets[b])>=radius-.65:
            continue
        q = (np.clip((merit[pol,t,b]-.17)/.36,0.,1.)
             *np.clip((margin-.002)/.12,0.,1.)
             *np.clip((covering-.29)/.38,0.,1.)
             *np.clip((abs(face[i])-.20)/.38,0.,1.))
        quality[i] = q
        weight[i] = q*resolved*np.clip((y-5.)/22.,0.,1.)/(1.+(e/max(1.4,.39*px))**2)
    keys = ('frame','pts','shot','motion_ns','row','foot','position','frac','normal','width',
            'scale','height','length','face','source_sha256','assembly_sha256','camera_sha256')
    result = {k:data[k] for k in keys}
    uv = data['predicted']+distance[...,None]*data['normal']
    result.update(uv=uv, distance=distance, weight=weight, quality=quality, considered=use,
                  evidence=evidence,choice=choice,fields=['polarity','intercept','slope',
                  'score','margin','coverage'])
    return result
