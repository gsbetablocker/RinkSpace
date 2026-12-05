"""Whole-body observations for rotated and extended postures on the native image."""
import numpy as np
import cv2
from unittest.mock import patch
from .action_clip_input import _official_frames
from .programme_seed import read_binding,write_packet


def measure(reg,out,weights,shots):
    import onnxruntime as ort
    from rtmlib import RTMPose
    cv2.setNumThreads(1)
    options=ort.SessionOptions();options.intra_op_num_threads=3;options.inter_op_num_threads=1
    constructor=ort.InferenceSession
    with patch.object(ort,'InferenceSession',side_effect=lambda **kw:constructor(sess_options=options,**kw)):
        detector=RTMPose(str(weights),model_input_size=(288,384),device='cpu')
    rec,clock,offsets,names=read_binding(reg)
    for name in shots:
        with np.load(out/'subject_review'/(name+'_pixels.npz')) as z: pts=z['pts'];boxes=z['boxes']
        all_obs=[]
        for i,(t,im) in enumerate(_official_frames(rec['source']['path'],pts)):
            box=boxes[i];c=(box[:2]+box[2:])*.5;d=max(*(box[2:]-box[:2]),40.)*1.45
            candidates=[]
            for angle in [0,90,180,270]:
                M=cv2.getRotationMatrix2D(c,angle,384/d);M[:,2]+=np.array([192.,192.])-c
                warp=cv2.warpAffine(im,M,(384,384),borderMode=cv2.BORDER_CONSTANT)
                half=(box[2:]-box[:2])*192/d
                if angle%180:half=half[::-1]
                roi=np.r_[192-half,192+half]
                xy,conf=detector(warp,[roi])
                src=cv2.transform(xy.astype(np.float32),cv2.invertAffineTransform(M))
                candidates.append(np.column_stack([src[0],conf[0]]))
            all_obs.append(candidates)
        obs=np.stack(all_obs)
        write_packet(out/'subject_review'/(name+'_turned.npz'),pts=pts,raw=obs,source_sha256=rec['source']['sha256'])
        print(name,len(obs),flush=True)


def combine(variants,box,standard):
    # Consensus from independently rotated views, preserving a coherent chain on each limb.
    candidates=np.concatenate([standard[:,None],variants],axis=1)
    result=standard.copy()
    scale=np.maximum(box[:,2:]-box[:,:2],1).max(1)
    groups=[[0,1,2,3,4],[5,6,11,12],[7,9],[8,10],[13,15,17,18,19],[14,16,20,21,22],
            list(range(91,112)),list(range(112,133))]
    for group in groups:
        q=candidates[:,:,group].copy()
        xy=np.nan_to_num(q[...,:2]);conf=np.nan_to_num(q[...,2])
        sep=np.linalg.norm(xy[:,:,None]-xy[:,None],axis=-1)/scale[:,None,None,None]
        affinity=np.exp(-(.5/.075**2)*sep**2)
        score=(conf*(.60+.40*(affinity*conf[:,None]).mean(2))).mean(-1)
        # Penalize physical identity changing back and forth with the pose detector.
        outgoing=score[0];back=[]
        for i in range(1,len(q)):
            motion=np.linalg.norm(xy[i-1,:,None]-xy[i,None],axis=-1)/scale[i]
            penalty=(np.minimum(motion,.65)*np.minimum(conf[i-1,:,None],conf[i,None])).mean(-1)
            choices=outgoing[:,None]-1.9*penalty-.025*(1-np.eye(q.shape[1]))
            back.append(choices.argmax(0));outgoing=choices.max(0)+score[i]
        k=int(outgoing.argmax());route=[k]
        for prev in reversed(back):
            k=prev[k];route.append(k)
        result[:,group]=q[np.arange(len(q)),route[::-1]]
    return result


def wide_views(reg,out,model,runtime,events,*,mask_suffix='_wide_mask.npz',include_source_box=False):
    """Decode RTMW-x on source masks wide enough to contain a raised skate."""
    import sys,json
    import torch
    sys.path[:0]=[str(runtime/'exmr_packages'),str(runtime/'ExMR')]
    import onnxruntime as ort
    from exmr.preprocessing.keypoints import rtmw
    from .programme_seed import log
    from .action_clip_input import _sha256
    rec,pts,off,names=read_binding(reg);opts=ort.SessionOptions()
    opts.log_severity_level=3;opts.intra_op_num_threads=2;cv2.setNumThreads(1)
    sess=ort.InferenceSession(str(model),sess_options=opts,providers=['CUDAExecutionProvider','CPUExecutionProvider'])
    if sess.get_providers()[0]!='CUDAExecutionProvider':raise RuntimeError('RTMW-x CUDA provider unavailable')
    key=sess.get_inputs()[0].name;model_hash=_sha256(model)
    event_data=json.loads(events.read_text(encoding='utf8'))
    if event_data['source_sha256']!=rec['source']['sha256']:
        raise ValueError('Rotated crops belong to another source')
    action=[row['range'] for row in event_data['rotations']]+event_data.get('rotated_source_reads',[])
    mean=np.asarray(rtmw.MEAN,np.float32);std=np.asarray(rtmw.STD,np.float32)
    for shot,lo,hi in zip(names,off[:-1],off[1:]):
        stamps=pts[lo:hi];dest=out/'subject_review'/(shot+'_fullview.npz')
        mask_file=out/'subject_review'/(shot+mask_suffix)
        if dest.is_file():
            with np.load(dest) as done:
                if (str(done['model_sha256'])==model_hash and str(done['mask_sha256'])==_sha256(mask_file)
                        and str(done['source_sha256'])==rec['source']['sha256']
                        and str(done.get('events_sha256',''))==_sha256(events)
                        and bool(done.get('include_source_box',False))==include_source_box
                        and np.array_equal(done['pts'],stamps)):continue
        with np.load(mask_file) as z:roi=z['roi'];bits=z['mask_bits']
        roifile=out/'subject_review'/(shot+'_pixels.npz')
        with np.load(roifile if roifile.exists() else out/(shot+'_pixels.npz')) as z:box=z['boxes']
        angled=np.zeros(len(stamps),bool)
        for a,b in action:
            angled|=(stamps/12800>=a-.34)&(stamps/12800<=b+.34)
        degrees=[0,90,180,270,45,-45] if angled.any() else [0]
        result=np.zeros((len(stamps),len(degrees),133,3),np.float32)
        rows=[];tensors=[];matrices=[]
        def flush():
            if not rows:return
            sx,sy=sess.run(None,{key:np.stack(tensors)})
            xy,conf=rtmw._get_simcc_maximum(sx,sy)
            for (frame,view),coord,weight,M in zip(rows,xy*.5,conf,matrices):
                result[frame,view,:,:2]=cv2.transform(coord[None].astype(np.float32),cv2.invertAffineTransform(M))[0]
                result[frame,view,:,2]=weight
            tensors.clear();matrices.clear();rows.clear()
        for i,(stamp,bgr) in enumerate(_official_frames(rec['source']['path'],stamps)):
            if stamp!=stamps[i]:raise ValueError('Original source timestamp mismatch')
            yy,xx=np.nonzero(np.unpackbits(bits[i],axis=1))
            if len(xx):
                low=roi[i,:2]+np.array([xx.min(),yy.min()])*roi[i,2]/len(bits[i])
                high=roi[i,:2]+np.array([xx.max(),yy.max()])*roi[i,2]/len(bits[i])
            else:low,high=box[i,:2],box[i,2:]
            if include_source_box:
                low=np.minimum(low,box[i,:2])
                high=np.maximum(high,box[i,2:])
            center=(low+high)*.5;size=np.maximum(high-low,18.)
            for view,deg in enumerate(degrees):
                if view and not angled[i]:continue
                c,s=abs(np.cos(np.radians(deg))),abs(np.sin(np.radians(deg)))
                width=max(c*size[0]+s*size[1],.75*(s*size[0]+c*size[1]))*1.23
                M=cv2.getRotationMatrix2D(tuple(center),deg,288./width);M[:,2]+=[144-center[0],192-center[1]]
                patch=cv2.warpAffine(bgr,M,(288,384))
                tensors.append(np.ascontiguousarray(((patch-mean)/std).transpose(2,0,1),dtype=np.float32))
                rows.append((i,view));matrices.append(M)
                if len(rows)==12:flush()
        flush()
        write_packet(dest,pts=stamps,raw=result,view_degrees=degrees,source_sha256=rec['source']['sha256'],
                     model_sha256=model_hash,mask_sha256=_sha256(mask_file),score_type='RTMW-x raw SimCC maximum',
                     include_source_box=include_source_box,events_sha256=_sha256(events))
        log(out,'native_full_extent_pose',shot=shot,exposures=len(stamps),rotated_exposures=int(angled.sum()))


def source_peak_confidence(peak, *, wide=False):
    """The two SimCC peak scales used by the November original-image pipeline."""
    from scipy.special import expit
    centre, spread = (4.2, 1.05) if wide else (3.55, .80)
    peak = np.asarray(peak)
    score = expit((peak-centre)/spread)
    return np.where(peak > 0, score, 0.) if wide else score


def source_agreement(out,names,pts,src,parent,free_uv,active):
    """Select whole physical limb observations on native images across consecutive views."""
    # RTMW SimCC peaks are raw scores. Their numerical range differs from the
    # independent detector's [0,1] confidence; retain the raw packets on disk.
    original=src['whole'].copy();src['whole'][:,:,2]=source_peak_confidence(original[:,:,2])
    symmetry=np.arange(133)
    for a,b in [(1,2),(3,4),(5,6),(7,8),(9,10),(11,12),(13,14),(15,16),
                (17,20),(18,21),(19,22),*zip(range(91,112),range(112,133))]:
        symmetry[a],symmetry[b]=b,a
    groups=[[0,1,2,3,4,5,6,11,12],[7,9],[8,10],[13,15,17,18,19],[14,16,20,21,22],
            list(range(91,112)),list(range(112,133))]
    start=0
    for name in names:
        with np.load(out/'subject_review'/(name+'_fullview.npz')) as z:
            views=z['raw'];m=len(views);sl=slice(start,start+m);np.testing.assert_array_equal(pts[sl],z['pts'])
        with np.load(parent.with_suffix('')/(name+'.npz')) as z:j=z['joint55_uv'];boots=z['skate6_uv']
        views[:,:,:,2]=source_peak_confidence(views[:,:,:,2],wide=True)
        options=np.concatenate((src['whole'][sl,None],views,views[:,:,symmetry]),axis=1)
        box=src['boxes'][sl];scale=np.maximum(55,(box[:,2:]-box[:,:2]).max(1))
        old=options[:,0];raw=src['raw'][sl]
        for k,group in enumerate(groups):
            x=options[:,:,group];xy=np.nan_to_num(x[...,:2]);w=x[...,2]
            prior=old[:,group,:2].copy();score=w.mean(2)-.07*np.arange(x.shape[1])[None,:]/x.shape[1]
            # Hands and the upper body keep their independent native track.
            # The source outline and same-frame landmarks prevent a rotated
            # view from selecting the official or spectator behind the athlete.
            agree=np.linalg.norm(xy-prior[:,None],axis=3)/scale[:,None,None]
            score-=1.1*np.minimum(agree,.40).mean(2)
            if k<=4:
                members=np.array(group)<17;rr=raw[:,np.array(group)[members]]
                dist=np.linalg.norm(xy[:,:,members]-np.nan_to_num(rr[:,None,:,:2]),axis=3)/scale[:,None,None]
                score-=2.4*(np.minimum(dist,.55)*np.nan_to_num(rr[:,None,:,2])).mean(2)
            if k in (3,4):
                side=k-3
                centre=xy[:,:,2:].mean(2)
                track=boots[:,side,:3].mean(1)
                trust=active[sl,side]
                goal=track*(1-trust[:,None])+free_uv[sl,side]*trust[:,None]
                err=np.linalg.norm(centre-goal[:,None],axis=2)/scale[:,None]
                score-=(1.8+12*trust[:,None])*np.minimum(err,1.)
                other=boots[:,1-side,:3].mean(1);sep=np.linalg.norm(goal-other,axis=1)/scale
                cost=np.linalg.norm(centre-other[:,None],axis=2)/scale[:,None]
                score-=1.5*np.maximum(0,np.minimum(sep[:,None]*.65,.2)-cost)
            if k in (5,6):
                side=k-5;wrist=src['whole'][sl,9+side,:2]
                score-=4*np.minimum(np.linalg.norm(xy[:,:,0]-wrist[:,None],axis=2)/scale[:,None],.55)
            score=np.where(w.mean(2)>.025,score,-100)
            prev=score[0];back=[]
            for i in range(1,m):
                motion=np.linalg.norm(xy[i-1,:,None]-xy[i,None],axis=3).mean(2)/scale[i]
                links=prev[:,None]-2.8*np.minimum(motion,.45)-.085*(1-np.eye(x.shape[1]))
                back.append(links.argmax(0));prev=links.max(0)+score[i]
            state=int(prev.argmax());seq=[state]
            for backstep in reversed(back):state=int(backstep[state]);seq.append(state)
            src['whole'][sl,group]=x[np.arange(m),seq[::-1]]
        start+=m
