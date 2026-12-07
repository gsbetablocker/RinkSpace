"""Measure a skater directly on the native exposures of a registered programme."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .action_clip_input import _official_frames, _sha256


def log(directory, stage, **fields):
    row = dict(time=time.time(), stage=stage, **fields)
    with (directory / 'run.jsonl').open('a', encoding='utf8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    print(stage, fields.get('shot', ''), fields.get('frames', ''), flush=True)


def write_packet(path, **arrays):
    pending = path.with_suffix('.pending.npz')
    np.savez_compressed(pending, **arrays)
    pending.replace(path)


def read_binding(path):
    record = json.loads(path.read_text(encoding='utf8'))
    if 'path' not in record['source'] and 'registered_path' in record['source']:
        record['source']['path'] = record['source']['registered_path']
    for entry in (record['camera'], record['source']):
        if _sha256(entry['path']) != entry['sha256']:
            raise ValueError('Input changed: ' + entry['path'])
    from .programme_camera import registered_camera_arrays
    data = registered_camera_arrays(path, record)
    pts, offsets, shots = (data[k] for k in ('source_pts', 'source_offsets', 'shot_ids'))
    if (len(offsets) != len(shots)+1 or offsets[0] != 0 or offsets[-1] != len(pts)
            or np.any(np.diff(offsets)<=0) or np.any(np.diff(pts) <= 0)):
        raise ValueError('Invalid exposure clock')
    return record, pts, offsets, shots


def skater_path(rows, width, height):
    """Choose one coherent track within a shot, retaining all alternatives on disk."""
    valid = [i for i, boxes in enumerate(rows) if len(boxes)]
    selected = np.full(len(rows), -1, dtype=int)
    previous = None
    back = []
    for i in valid:
        b = rows[i]
        centre = (b[:, :2] + b[:, 2:4]) / 2
        size = np.maximum(b[:, 2:4] - b[:, :2], 1)
        score = np.log(b[:, 4].clip(.001)) + .9*np.log(size[:,1]/height)
        score -= 2*np.linalg.norm((centre-[width/2,height*.55])/[width,height], axis=1)
        if previous is None:
            best = score
        else:
            distance = np.linalg.norm((prev_c[:,None]-centre)/np.maximum(prev_s[:,None],size),axis=-1)
            size_change = np.linalg.norm(np.log(size/prev_s[:,None]),axis=-1)
            transition = best[:,None] - (5*distance + 2*size_change)/np.sqrt(i-previous)
            back.append(transition.argmax(0))
            best = transition.max(0) + score
        previous, prev_c, prev_s = i, centre, size
    if valid:
        k = int(best.argmax())
        for j in range(len(valid)-1,-1,-1):
            selected[valid[j]] = k
            if j: k = int(back[j-1][k])
    return selected


def measure(registration, output, weights):
    from ultralytics import YOLO
    output.mkdir(parents=True,exist_ok=True)
    record, pts, offsets, shots = read_binding(registration)
    model = YOLO(str(weights))
    identity = dict(registration_sha256=_sha256(registration),source_sha256=record['source']['sha256'],
                    detector_sha256=_sha256(weights))
    log(output,'source_detection_start',frames=len(pts),shots=len(shots),device='cuda:0',**identity)
    for name,lo,hi in zip(shots,offsets[:-1],offsets[1:]):
        shot_pts = pts[lo:hi]
        path = output / (str(name)+'_pixels.npz')
        if path.exists():
            with np.load(path) as z:
                if all(str(z[k])==v for k,v in identity.items()) and np.array_equal(z['pts'],shot_pts):
                    continue
            raise ValueError(f'Different measurements already present at {path}')
        boxes, joints, batch = [], [], []
        for stamp,img in _official_frames(record['source']['path'],shot_pts):
            batch.append(img)
            if len(batch)<12 and stamp!=shot_pts[-1]:continue
            pred = model.predict(batch,imgsz=960,device=0,conf=.18,classes=[0],verbose=False)
            for result in pred:
                boxes.append(result.boxes.data.cpu().numpy()[:,:5].copy())
                if result.keypoints is None and len(boxes[-1])==0:
                    joints.append(np.empty((0,17,3),dtype=np.float32))
                else:
                    joints.append(result.keypoints.data.cpu().numpy().reshape(-1,17,3).copy())
            batch.clear()
        selected = skater_path(boxes,1920,1080)
        raw=np.full((len(shot_pts),17,3),np.nan,np.float32)
        roi=np.full((len(shot_pts),4),np.nan,np.float32)
        for i in np.flatnonzero(selected>=0):
            k=selected[i]; raw[i]=joints[i][k]; roi[i]=boxes[i][k,:4]
        write_packet(path,pts=shot_pts,source_time_base=[1,12800],raw=raw,boxes=roi,
                     all_boxes=np.concatenate(boxes),all_raw=np.concatenate(joints),
                     offsets=np.r_[0,np.cumsum([len(b) for b in boxes])],selected=selected,**identity)
        log(output,'source_pixels',shot=str(name),frames=len(shot_pts),detected=int((selected>=0).sum()),
            first_pts=int(shot_pts[0]),last_pts=int(shot_pts[-1]),path=str(path))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('registration',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('weights',type=Path)
    args=cli.parse_args()
    measure(args.registration.resolve(),args.output.resolve(),args.weights.resolve())
