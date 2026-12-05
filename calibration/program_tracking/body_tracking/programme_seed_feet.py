"""Gather shoe landmarks and associate visible blade candidates on original exposures."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from .action_clip_input import _official_frames, _sha256
from .blade_temporal import associate_candidates
from .blade_tracking import candidates
from .programme_seed import log, read_binding, write_packet


def run(registration, output, samples, weights, shots):
    import onnxruntime as ort
    from rtmlib import RTMPose
    record, clock, offsets, names = read_binding(registration)
    source = json.loads(samples.read_text(encoding='utf8'))
    if source['source_sha256'] != record['source']['sha256'] or not weights.is_file():
        raise ValueError('Missing detector or mismatched source')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    constructor = ort.InferenceSession
    with patch.object(ort,'InferenceSession',side_effect=lambda **kw: constructor(sess_options=options,**kw)):
        detector = RTMPose(str(weights),model_input_size=(288,384),device='cpu')
    cv2.setNumThreads(2)
    log(output,'shoe_source_start',shots=shots,model_sha256=_sha256(weights))
    for shot in shots:
        j = names.tolist().index(shot)
        pts = clock[offsets[j]:offsets[j+1]]
        folder = output / shot / 'shoe_evidence'
        folder.mkdir(parents=True,exist_ok=True)
        with np.load(output/(shot+'_pixels.npz')) as z:
            np.testing.assert_array_equal(pts,z['pts'])
            boxes = z['boxes']
        rows, records, joints = [], [], []
        for i,(t,bgr) in enumerate(_official_frames(record['source']['path'],pts)):
            box = boxes[i]
            raw = np.full((133,3),np.nan,np.float32)
            if np.isfinite(box).all():
                xy,score = detector(bgr,[box])
                raw = np.column_stack([xy[0],score[0]])
            joints.append(raw)
            feet = raw[13:23]
            visible = np.isfinite(feet).all(1) & (feet[:,2]>.25)
            if visible.any():
                xy = feet[visible,:2]
                pad = max(30.,(box[3]-box[1])*.15)
                lo = np.clip(np.floor(xy.min(0)-pad),0,[1919,1079]).astype(int)
                hi = np.clip(np.ceil(xy.max(0)+pad),lo+1,[1920,1080]).astype(int)
            else:
                lo,hi = np.array([0,0]),np.array([2,2])
            crop = bgr[lo[1]:hi[1],lo[0]:hi[0]]
            file = folder/f'{t}.png'
            if not cv2.imwrite(str(file),crop):
                raise OSError(str(file))
            pair = []
            for foot in (0,1):
                use = [13+foot,15+foot,17+3*foot,18+3*foot,19+3*foot]
                valid = np.isfinite(raw[use]).all() and np.min(raw[use,2])>.25
                pair.append(candidates(crop,lo,raw,box[3]-box[1],foot) if valid else [])
            rows.append(dict(pts=t,source_seconds=t/12800,lower_body_inferred=not visible.any(),
                             crop_xyxy=[*lo.tolist(),*hi.tolist()],file=str(file)))
            records.append(dict(pts=t,candidates=pair))
            if (i+1)%50==0:
                log(output,'shoe_pixels',shot=shot,frames=i+1)
        def save(name,data):
            (folder/name).write_text(json.dumps(data,default=lambda a:a.tolist()),encoding='utf8')
        save('source_index.json',dict(rows=rows))
        save('candidates.json',dict(records=records))
        anchors=[dict(pts=s['pts'],foot=['left','right'].index(s['foot']),uv=s['segment'])
                 for s in source['samples'] if s['shot']==shot and s.get('role')!='check']
        save('source_anchors.json',dict(blade_curves=anchors))
        packet=folder/'wholebody.npz'
        raw=np.stack(joints)
        write_packet(packet,pts=pts,raw=raw,kp2d_coco23=raw[:,:23],source_sha256=source['source_sha256'])
        tracks=associate_candidates(output,folder,folder/'source_anchors.json',wholebody_path=packet)
        log(output,'shoe_sources_ready',shot=shot,frames=len(pts),counts=tracks['counts'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('registration','output','samples','weights'):
        cli.add_argument(key,type=Path)
    cli.add_argument('shots',nargs='+')
    a=cli.parse_args()
    run(a.registration.resolve(),a.output.resolve(),a.samples.resolve(),a.weights.resolve(),a.shots)
