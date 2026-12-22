"""Read one visible athlete outline per native exposure, independently of the fitted figure."""
import cv2
import numpy as np
from .action_clip_input import _official_frames,_sha256
from .programme_seed import read_binding,write_packet,log


def image_model(weights,side):
    import torch
    from safetensors.torch import load_file
    from transformers import Sam2Config,Sam2VideoConfig,Sam2Model
    cv2.setNumThreads(1)
    cfg=Sam2VideoConfig.from_pretrained(str(weights),local_files_only=True)
    config=Sam2Config(vision_config=cfg.vision_config.to_dict(),mask_decoder_config=cfg.mask_decoder_config.to_dict(),
                      prompt_encoder_config=cfg.prompt_encoder_config.to_dict())
    config.vision_config.backbone_feature_sizes=[[side//d,side//d] for d in (4,8,16)]
    config.prompt_encoder_config.image_size=side
    model=Sam2Model(config).eval().requires_grad_(False)
    checkpoint=weights/'model.safetensors'
    tensors=load_file(str(checkpoint))
    model.load_state_dict({k:tensors[k] for k in model.state_dict()},strict=True)
    model=model.cuda().bfloat16()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    return model,mean,std,_sha256(checkpoint)


def source_prompt_boxes(out, name, pts, source_sha):
    from scipy.ndimage import median_filter
    with np.load(out/(name+'_pixels.npz')) as z, np.load(out/'subject_review'/(name+'_limbs.npz')) as limbs:
        for packet in (z, limbs):
            np.testing.assert_array_equal(packet['pts'], pts)
            if str(packet['source_sha256']) != source_sha:
                raise ValueError('Image-based athlete prompts refer to another original')
        boxes, pose = z['boxes'].copy(), limbs['whole'][:,:23].copy()
    frames = np.arange(len(boxes))
    good = np.isfinite(boxes).all(1)
    if not good.any():
        raise ValueError('No native athlete detection in shot '+name)
    for dim in range(4):
        boxes[~good,dim] = np.interp(frames[~good],frames[good],boxes[good,dim])
    expanded = boxes.copy()
    prompts = np.zeros((len(boxes),5,2),np.float32)
    for i,(box,obs) in enumerate(zip(boxes,pose)):
        uv = obs[:,:2]
        span = max(72., *(box[2:]-box[:2]))
        visible = ((obs[:,2]>1.65) & np.isfinite(obs).all(1) &
                   ((uv>[2,2]) & (uv<[1917,1077])).all(1) &
                   ((uv>=box[:2]-.58*span) & (uv<=box[2:]+.58*span)).all(1))
        if visible.any():
            expanded[i,:2] = np.minimum(box[:2],uv[visible].min(0)-.06*span)
            expanded[i,2:] = np.maximum(box[2:],uv[visible].max(0)+.06*span)
        trunk = [j for j in (5,6,11,12) if visible[j]]
        face = [j for j in (0,1,2,3,4) if visible[j]]
        inside = uv[trunk].mean(0) if trunk else (uv[face].mean(0) if face else (box[:2]+box[2:])/2)
        prompts[i] = inside
        # Mid-segment samples stay inside the subject near the ice and image borders.
        for k,(a,b) in enumerate(((0,0),(5,7),(6,8),(11,13)),1):
            if visible[a] and visible[b]:
                prompts[i,k] = .5*(uv[a]+uv[b])
    boxes += median_filter(expanded-boxes,(3,1),mode='nearest')
    boxes[:,::2] = boxes[:,::2].clip(0,1919)
    boxes[:,1::2] = boxes[:,1::2].clip(0,1079)
    return boxes,prompts


def collect(reg,out,weights,side=384,*,extended=False,actor_prompts=False):
    import torch
    model,mean,std,model_hash=image_model(weights,side)
    rec,pts,offsets,names=read_binding(reg)
    for name,lo,hi in zip(names,offsets[:-1],offsets[1:]):
        path=out/'subject_review'/(name+('_wide_mask.npz' if extended else '_mask.npz'))
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(z['pts'],pts[lo:hi])
                if str(z['model_sha256'])!=model_hash or bool(z.get('actor_prompts',False))!=actor_prompts:
                    raise ValueError('Mask model or subject prompt mode changed')
            continue
        if actor_prompts:
            boxes,seeds=source_prompt_boxes(out,name,pts[lo:hi],rec['source']['sha256'])
            dress=seeds[:,0]
        else:
            with np.load(out/'subject_review'/(name+'_pixels.npz')) as z:boxes=z['boxes'];dress=z['costume_xy']
        if extended and not actor_prompts:
            from scipy.ndimage import median_filter
            with np.load(out/'subject_review'/(name+'_limbs.npz')) as z:
                body=z['whole'][:,5:23]
            revised=boxes.copy()
            for i,(box,obs) in enumerate(zip(boxes,body)):
                xy=obs[:,:2];size=max(*(box[2:]-box[:2]),80.)
                good=(obs[:,2]>2.3)&(xy[:,0]>1)&(xy[:,0]<1918)&(xy[:,1]>1)&(xy[:,1]<1078)
                good&=(np.maximum(xy-box[2:],box[:2]-xy)<.60*size).all(1)
                if good.any():
                    revised[i,:2]=np.minimum(box[:2],xy[good].min(0)-.04*size)
                    revised[i,2:]=np.maximum(box[2:],xy[good].max(0)+.04*size)
            delta=median_filter(revised-boxes,(5,1),mode='nearest')
            boxes=boxes+delta
            boxes[:,::2]=boxes[:,::2].clip(0,1919);boxes[:,1::2]=boxes[:,1::2].clip(0,1079)
        images=[];prompts=[];locations=[];masks=[];quality=[]
        for i,(t,im) in enumerate(_official_frames(rec['source']['path'],pts[lo:hi])):
            box=boxes[i]
            size=float(max(*(box[2:]-box[:2]),72.)*1.20);xy=(box[:2]+box[2:]-size)/2
            factor=side/size
            tr=np.array([[factor,0,-xy[0]*factor],[0,factor,-xy[1]*factor]])
            images.append(cv2.warpAffine(im,tr,(side,side),flags=cv2.INTER_LINEAR)[:,:,::-1].copy())
            prompts.append((box-np.tile(xy,2))*factor)
            locations.append([*xy,size])
            if len(images)<8 and i+1<len(boxes): continue
            b=len(images);idx=i+1-b
            with torch.inference_mode():
                rgb=torch.from_numpy(np.stack(images)).cuda().permute(0,3,1,2).float()/255
                inputs=torch.as_tensor(np.stack(prompts),device='cuda',dtype=torch.float32)[:,None]
                kwargs={}
                if actor_prompts:
                    loc=np.asarray(locations[idx:i+1])
                    samples=(seeds[idx:i+1]-loc[:,None,:2])*side/loc[:,None,2:]
                    kwargs['input_points']=torch.as_tensor(samples,device='cuda',dtype=torch.float32)[:,None]
                    kwargs['input_labels']=torch.ones((b,1,seeds.shape[1]),device='cuda',dtype=torch.int64)
                result=model(pixel_values=((rgb-mean)/std).bfloat16(),input_boxes=inputs,multimask_output=True,**kwargs)
                logits=result.pred_masks[:,0].float().cpu().numpy();q=result.iou_scores[:,0].float().cpu().numpy()
            for k in range(b):
                binary=logits[k]>0;h,w=binary.shape[-2:]
                at=(dress[idx+k]-locations[idx+k][:2])/locations[idx+k][2]*[w,h]
                xx,yy=np.clip(at.astype(int),[0,0],[w-1,h-1])
                scores=q[k]-.20*(~binary[:,yy,xx])-.42*((binary.mean((1,2))<.045)|(binary.mean((1,2))>.82))
                pick=int(np.argmax(scores));mask=binary[pick]
                masks.append(np.packbits(mask,axis=-1));quality.append(float(scores[pick]))
            images.clear();prompts.clear()
        write_packet(path,pts=pts[lo:hi],roi=locations,mask_bits=masks,quality=quality,
                     source_sha256=rec['source']['sha256'],model_sha256=model_hash,actor_prompts=actor_prompts)
        log(out,'source_silhouette',shot=name,frames=len(masks),median_confidence=float(np.median(quality)))


def measured_masks(reg,out,weights,shot,ranges,destination,*,side=512,limb_reads=None):
    """Remeasure source outlines from visible limb and trunk prompts on specified exposures."""
    import torch
    record,clock,offsets,names=read_binding(reg)
    k=list(names).index(shot);pts=clock[offsets[k]:offsets[k+1]]
    model,mean,std,model_hash=image_model(weights,side)
    original=out/'subject_review'/(shot+'_mask.npz')
    detections=out.parent/(shot+'_pixels.npz')
    if not detections.is_file():
        detections=out/(shot+'_pixels.npz')
    with np.load(detections) as z,np.load(original) as previous:
        for packet in (previous,z):
            np.testing.assert_array_equal(packet['pts'],pts)
            if str(packet['source_sha256'])!=record['source']['sha256']:
                raise ValueError('Masks and pose must match the source film')
        boxes=z['boxes'];raw=z['raw']
        num,den=z.get('source_time_base',record['source'].get('time_base',[1,12800]))
    t=pts*float(num)/den
    use=np.zeros(len(pts),bool)
    for a,b in ranges:
        use|=(t>=a)&(t<=b)
    ids=np.flatnonzero(use)
    filmed=None
    if limb_reads is not None:
        import json
        from scipy.interpolate import PchipInterpolator
        doc=json.loads(limb_reads.read_text(encoding='utf8'))
        if doc['source_sha256']!=record['source']['sha256']:
            raise ValueError('Different original for the extended-limb silhouette')
        np.testing.assert_allclose(pts*doc['time_base'][0]/doc['time_base'][1],t,rtol=0,atol=1e-8)
        regions=[v for v in doc['regions'] if v['shot']==shot and 'bridge_free_leg' in v]
        if len(regions)!=1:raise ValueError('Expected one filmed extended leg in the selected shot')
        region=regions[0];foot=region['bridge_free_leg']['side']
        direct=[r for r in region['rows'] if r['role']=='fit' and r['material']==foot+'_boot']
        ticks=np.array([r['pts'] for r in direct])
        if (len(ticks)<2 or np.any(np.diff(ticks)<=0) or not np.isin(ticks,pts).all()
                or not len(ids) or pts[ids[0]]<ticks[0] or pts[ids[-1]]>ticks[-1]):
            raise ValueError('The selected exposures need bracketing photographed boot positions')
        filmed=PchipInterpolator(ticks,[r['uv'] for r in direct])(pts[ids])
        knee,ankle,hip=(13,15,11) if foot=='left' else (14,16,12)
    rois=[];masks=[];scores=[]
    for row,(i,(stamp,bgr)) in enumerate(zip(ids,_official_frames(record['source']['path'],pts[ids]),strict=True)):
        if stamp!=pts[i]:raise ValueError('Incorrect original exposure')
        box=boxes[i];pose=raw[i].copy()
        if filmed is not None:
            # The original detector put the elevated boot next to the stance
            # ankle. Use the photographed boot and an interior shank prompt.
            pose[ankle,:2]=filmed[row];pose[ankle,2]=1
            pose[knee,:2]=.48*pose[hip,:2]+.52*filmed[row];pose[knee,2]=1
        visible=(pose[:,2]>.30)&np.isfinite(pose).all(1)
        if not np.isfinite(box).all() or visible[[5,6,11,12]].sum()<2:
            raise ValueError('Missing source torso for a requested mask')
        span=np.max(box[2:]-box[:2])
        good=visible&((pose[:,:2]>=box[:2]-.18*span)&(pose[:,:2]<=box[2:]+.18*span)).all(1)
        if filmed is not None:good[[knee,ankle]]=True
        low=np.minimum(box[:2],pose[good,:2].min(0));high=np.maximum(box[2:],pose[good,:2].max(0))
        if filmed is not None:
            low=np.minimum(low,filmed[row]-.065*span);high=np.maximum(high,filmed[row]+.065*span)
            span=np.max(high-low)
        size=float(max(*(high-low),80)*1.34);xy=(low+high-size)*.5
        fac=side/size;M=np.array([[fac,0,-xy[0]*fac],[0,fac,-xy[1]*fac]])
        rgb=cv2.warpAffine(bgr,M,(side,side))[:,:,::-1].copy()
        body=(pose[:,:2]-xy)*fac
        trunk=np.flatnonzero(good&np.isin(np.arange(len(good)),[5,6,11,12]))
        centre=body[trunk].mean(0)
        # Elbows, knees and ankles give the model separate prompts on narrow, rapidly moving limbs.
        positive=[centre]+[body[h] for h in (5,6,11,12,7,8,13,14,15,16,9,10) if good[h] and pose[h,2]>.53]
        bounds=(np.r_[low,high]-np.tile(xy,2))*fac
        skeleton=np.zeros((side,side),np.uint8)
        for a,b in [(0,5),(0,6),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]:
            if good[a] and good[b]:
                cv2.line(skeleton,tuple(body[a].round().astype(int)),tuple(body[b].round().astype(int)),1,3)
        if len(trunk)>=3:cv2.fillConvexPoly(skeleton,cv2.convexHull(body[trunk].round().astype('int32')),1)
        dist=cv2.distanceTransform(1-skeleton,cv2.DIST_L2,3)/fac
        negative=[]
        for y in np.linspace(bounds[1],bounds[3],4):
            for x in np.linspace(bounds[0],bounds[2],4):
                if dist[int(y),int(x)]>.19*span:negative.append([x,y])
        variants=[]
        with torch.inference_mode():
            image=torch.from_numpy(rgb).cuda().permute(2,0,1)[None].float()/255
            encoded=model.get_image_embeddings(((image-mean)/std).bfloat16())
            for prompts in ([centre],positive):
                points=np.asarray([*prompts,*negative])
                labels=[1]*len(prompts)+[0]*len(negative)
                pred=model(image_embeddings=encoded,input_boxes=torch.tensor(bounds,device='cuda',dtype=torch.float32)[None,None],
                           input_points=torch.tensor(points,device='cuda',dtype=torch.float32)[None,None],
                           input_labels=torch.tensor(labels,device='cuda')[None,None],multimask_output=True)
                logits=pred.pred_masks[0,0].float().cpu().numpy();confidence=pred.iou_scores[0,0].float().cpu().numpy()
                for score,logit in zip(confidence,logits):
                    binary=(logit>0).astype('uint8');h=len(binary)
                    pts2=np.clip(np.rint(np.asarray(positive)*h/side).astype(int),0,h-1)
                    cc,lab,stats,_=cv2.connectedComponentsWithStats(binary)
                    if cc<=1:continue
                    common=np.bincount(lab[pts2[:,1],pts2[:,0]],minlength=cc);common[0]=0
                    pick=int(common.argmax())
                    if pick==0:continue
                    mask=lab==pick
                    beyond=(cv2.resize(dist,(h,h))>.125*span)&mask
                    weight=(.40*score+.44*mask[pts2[:,1],pts2[:,0]].mean()
                            -.65*beyond.sum()/max(1,mask.sum()))
                    variants.append((weight,mask))
        if not variants:raise ValueError('No athlete mask in the source crop')
        value,mask=max(variants,key=lambda r:r[0])
        rois.append([*xy,size]);masks.append(np.packbits(mask,axis=1));scores.append(value)
    write_packet(destination,pts=pts[ids],roi=rois,mask_bits=masks,quality=scores,
                 source_sha256=record['source']['sha256'],model_sha256=model_hash,
                 **({'limb_reads_sha256':_sha256(limb_reads),'limb_reads_file':limb_reads.name,'shot':shot,
                     'previous_wide_mask_sha256':_sha256(out/'subject_review'/(shot+'_wide_mask.npz'))}
                    if limb_reads is not None else {}),
                 detection_sha256=_sha256(detections),original_mask_sha256=_sha256(original))
    return destination


def add_filmed_skate_outlines(reg,out,reads,shot,destination):
    """Add visible shoe pixels to the existing outline on explicitly traced exposures."""
    import json
    record,clock,offsets,names=read_binding(reg);k=list(names).index(shot)
    doc=json.loads(reads.read_text(encoding='utf8'))
    limb=reg.with_name(doc['limb_reads_file'])
    if doc['source_sha256']!=record['source']['sha256'] or _sha256(limb)!=doc['limb_reads_sha256']:
        raise ValueError('The traced boots and the photographed motion must share a source')
    material=json.loads(limb.read_text(encoding='utf8'))
    if material['source_sha256']!=doc['source_sha256'] or material['time_base']!=doc['time_base']:
        raise ValueError('The shoe and limb readings use different original exposures')
    import av
    with av.open(record['source']['path']) as media:
        tb=media.streams.video[0].time_base
        np.testing.assert_array_equal(doc['time_base'],[tb.numerator,tb.denominator])
    parent=out/'subject_review'/(shot+'_wide_mask.npz')
    rows=[row for row in doc['outlines'] if row['shot']==shot]
    ticks=np.asarray([row['pts'] for row in rows],dtype=np.int64)
    if not len(ticks) or np.any(np.diff(ticks)<=0):
        raise ValueError('The traced outlines need distinct ordered native exposures')
    with np.load(parent) as z:
        np.testing.assert_array_equal(z['pts'],clock[offsets[k]:offsets[k+1]])
        if str(z['source_sha256'])!=doc['source_sha256']:raise ValueError('Different parent outline film')
        ids=np.searchsorted(z['pts'],ticks)
        if np.any(ids>=len(z['pts'])) or np.any(z['pts'][ids]!=ticks):
            raise ValueError('A traced boot does not lie in the indicated shot')
        rois=z['roi'][ids].astype(float);quality=z['quality'][ids];bits=z['mask_bits'][ids]
    side=bits.shape[1];polygons=[];padding=0
    for i,(row,roi) in enumerate(zip(rows,rois,strict=True)):
        xy=np.asarray(row['visible_polygon_uv'],float)
        if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<3 or not np.isfinite(xy).all():
            raise ValueError('Invalid photographed shoe polygon')
        points=np.rint((xy-roi[:2])*side/roi[2]).astype(np.int32)
        polygons.append(points)
        padding=max(padding,-int(points.min()),int(points.max())-side+1)
    # Expand by whole bitmap cells to retain every original mask pixel.
    padding=4*((padding+3)//4)
    revised=[]
    for i,points in enumerate(polygons):
        pitch=rois[i,2]/side
        mask=np.pad(np.unpackbits(bits[i],axis=1),padding)
        cv2.fillPoly(mask,[points+padding],1)
        rois[i,:2]-=padding*pitch;rois[i,2]+=2*padding*pitch
        revised.append(np.packbits(mask,axis=1))
    write_packet(destination,shot=shot,pts=ticks,roi=rois,mask_bits=revised,quality=quality,
                 source_sha256=doc['source_sha256'],previous_wide_mask_sha256=_sha256(parent),
                 limb_reads_file=limb.name,limb_reads_sha256=_sha256(limb),
                 outline_reads_file=reads.name,outline_reads_sha256=_sha256(reads))
    return destination


def collect_exposure_silhouettes(track, pose, frames, weights, *, batch=12):
    """One subject mask per original exposure/layer using source-only boxes.

    Keep detector prompts and quality for review. Camera, skate and body fit
    parameters never vote on foreground pixels. Repeated presentations share
    their exposure's mask, and dissolves retain both sets of prompts.
    """
    import torch
    from transformers import Sam2Model

    for key in ('frame', 'pts', 'shot'):
        np.testing.assert_array_equal(pose[key], getattr(track, key))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = Sam2Model.from_pretrained(str(weights), local_files_only=True)
    model = model.cuda().bfloat16().eval().requires_grad_(False)
    mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]
    ids = track.motion_axis().sample_rows
    n = len(ids)
    seed_rows = {(track.shot[r], track.frame[r]): i for i, r in enumerate(ids)}
    lookup = np.asarray([seed_rows[k] for k in zip(track.shot, track.exposure_frame)])
    boxes = np.asarray(pose['boxes'][ids], float)
    pix = pose['whole'][ids, :23].astype(float)
    box, roi, points = [], [], []
    for base, obs in zip(boxes, pix):
        span = max(70., *(base[2:]-base[:2]))
        bound = base.copy()
        ok = (np.isfinite(obs).all(1) & (obs[:, 2] > .46) &
              (abs(obs[:, :2]-(base[:2]+base[2:])*.5) < .71*span).all(1))
        if ok.any():
            bound[:2] = np.minimum(bound[:2], obs[ok, :2].min(0))
            bound[2:] = np.maximum(bound[2:], obs[ok, :2].max(0))
        center = .5*(bound[:2]+bound[2:])
        size = max(96., np.max(bound[2:]-bound[:2]))*1.33
        origin = center-size/2.
        positive = []
        for joints in ([5, 6, 11, 12], [0], [5, 6], [11, 12]):
            valid = [j for j in joints if ok[j]]
            if valid:
                positive.append(np.mean(obs[valid, :2], axis=0))
            else:
                positive.append(positive[0] if positive else center)
        points.append((np.array(positive)-origin)*1024./size)
        roi.append([*origin, size])
        box.append((bound+size*.035*np.array([-1., -1., 1., 1.])-np.tile(origin, 2))*1024./size)
    roi, box, points = [np.asarray(x, np.float32) for x in (roi, box, points)]
    masks, quality = [], []
    with torch.inference_mode():
        for start in range(0, n, batch):
            sl = slice(start, start+batch)
            crops = []
            for r, (x, y, length) in zip(ids[sl], roi[sl]):
                im = frames[track.frame[r]-track.frame.min()]
                fac = length/1024
                crop = cv2.warpAffine(im, np.array([[fac, 0., x], [0., fac, y]]), (1024, 1024),
                                      flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
                crops.append(crop)
            images = torch.as_tensor(np.ascontiguousarray(np.stack(crops)[..., ::-1]), device='cuda')
            im = (images.permute(0, 3, 1, 2).float()/255.-mean)/std
            out = model(pixel_values=im.bfloat16(),
                        input_boxes=torch.tensor(box[sl, None], device='cuda'),
                        input_points=torch.tensor(points[sl, None], device='cuda'),
                        input_labels=torch.ones((len(crops), 1, 4), dtype=torch.long, device='cuda'),
                        multimask_output=False)
            prob = out.pred_masks[:, 0, 0].float().cpu().numpy()
            masks.append(np.packbits(prob > 0, axis=-1))
            quality.append(out.iou_scores.float().cpu().numpy().reshape(-1))
            if start % (batch*25) == 0:
                print('source masks', start, n, np.round(np.median(quality[-1]), 3), flush=True)
    return dict(rows=ids, row_index=lookup, roi=roi, prompt_boxes=box, prompt_points=points,
                frame=track.frame[ids], pts=track.pts[ids], shot=track.shot[ids],
                mask_bits=np.concatenate(masks), quality=np.concatenate(quality),
                model_sha256=_sha256(weights/'model.safetensors'), source_sha256=pose['source_sha256'],
                camera_sha256=pose['camera_sha256'])

