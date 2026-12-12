"""Measure a skater directly on the native exposures of a registered programme."""
import argparse
import json
import shutil
import sys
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


def recover_reviewed_pixels(parent, destination, video, regions, detector):
    """Remeasure a reviewed athlete ROI on its original exposure, preserving full-frame candidates."""
    if Path(parent).resolve() == Path(destination).resolve():
        raise ValueError('Reviewed pixels require a separate destination')
    with np.load(parent, allow_pickle=False) as archive:
        data = dict(archive)
    clock = data['pts']
    stamps = sorted(regions)
    if not stamps or not np.isin(stamps, clock).all():
        raise ValueError('Reviewed ROI lies outside the shot')
    offsets = data['offsets']
    boxes = list(np.split(data['all_boxes'], offsets[1:-1]))
    joints = list(np.split(data['all_raw'], offsets[1:-1]))
    selected = data['selected'].copy()
    seen = []
    image_sizes = []
    for pts, image in _official_frames(video, np.asarray(stamps)):
        i = int(np.searchsorted(clock, pts))
        x0, y0, x1, y1 = regions[pts]
        h, w = image.shape[:2]
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(f'Invalid reviewed crop at {pts}')
        seen.append(pts)
        selected[i] = -1
        data['raw'][i] = np.nan
        data['boxes'][i] = np.nan
        used_size = 0
        # The reviewed crop centre identifies the skater in the original image.
        centre = np.array([x1-x0, y1-y0]) / 2
        for size in (960, 640, 480):
            result = detector.predict(image[y0:y1, x0:x1], imgsz=size, conf=.10, classes=[0],
                                      device='cpu', verbose=False)[0]
            candidates = result.boxes.data.cpu().numpy()
            matches = np.flatnonzero(((candidates[:, :2] <= centre) & (centre <= candidates[:, 2:4])).all(1))
            if not len(matches):
                continue
            k = int(matches[candidates[matches, 4].argmax()])
            b = candidates[k:k+1, :5].copy()
            b[:, :4] += [x0, y0, x0, y0]
            kp = result.keypoints.data[k:k+1].cpu().numpy().reshape(1, 17, 3).copy()
            valid = np.any(kp[:, :, :2] != 0, axis=-1)
            kp[:, :, :2][valid] += [x0, y0]
            selected[i] = len(boxes[i])
            boxes[i] = np.concatenate((boxes[i], b))
            joints[i] = np.concatenate((joints[i], kp))
            data['boxes'][i], data['raw'][i] = b[0, :4], kp[0]
            used_size = size
            break
        image_sizes.append(used_size)
    np.testing.assert_array_equal(seen, stamps)
    data.update(original_selected=data['selected'], selected=selected, all_boxes=np.concatenate(boxes),
                all_raw=np.concatenate(joints), offsets=np.r_[0, np.cumsum([len(b) for b in boxes])],
                reviewed_search_pts=np.array(stamps), reviewed_search_xyxy=[regions[t] for t in stamps],
                reviewed_detector_sizes=image_sizes,
                full_frame_pixels_parent=str(parent), full_frame_pixels_sha256=_sha256(parent))
    write_packet(destination, **data)


def review_measurements(registration, parent, output, weights, events):
    from ultralytics import YOLO
    record, pts, offsets, names = read_binding(registration)
    notes = json.loads(events.read_text(encoding='utf8'))
    if notes['source_sha256'] != record['source']['sha256'] or notes['source_time_base'] != [1, 12800]:
        raise ValueError('Reviewed search regions belong to a different source clock')
    rows = notes['athlete_search_regions']
    regions = {row['pts']: row['xyxy'] for row in rows}
    if len(regions) != len(rows) or not set(regions).issubset(pts.tolist()):
        raise ValueError('Expected unique reviewed PTS on the registered camera clock')
    if parent.resolve() == output.resolve():
        raise ValueError('Keep original full-frame measurements in a separate directory')
    output.mkdir(parents=True, exist_ok=True)
    detector = YOLO(str(weights))
    detector_hash, binding_hash = _sha256(weights), _sha256(registration)
    for shot, lo, hi in zip(names, offsets[:-1], offsets[1:], strict=True):
        source = parent / (shot + '_pixels.npz')
        dest = output / source.name
        with np.load(source, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['pts'], pts[lo:hi])
            if str(z['detector_sha256']) != detector_hash or str(z['registration_sha256']) != binding_hash:
                raise ValueError(f'Full-frame detector or registration differs in {shot}')
        crop = {p: box for p, box in regions.items() if pts[lo] <= p <= pts[hi-1]}
        if crop:
            recover_reviewed_pixels(source, dest, record['source']['path'], crop, detector)
        elif not dest.exists() or _sha256(dest) != _sha256(source):
            shutil.copyfile(source, dest)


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


_RTMW_INPUT_SIZE = (288, 384)  # width, height
_RTMW_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_RTMW_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
_RTMW_BOX_PADDING = 1.25
_COCO17_FLIP_PAIRS = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))


def _rtmw_top_down_crop(image, bbox_xyxy, padding=_RTMW_BOX_PADDING):
    """Crop a person box into the fixed RTMW (288x384) top-down affine frame."""
    import cv2
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
    scale = np.array([max(x2 - x1, 1.0) * padding, max(y2 - y1, 1.0) * padding], dtype=np.float32)
    dst_w, dst_h = _RTMW_INPUT_SIZE
    aspect = dst_w / dst_h
    if scale[0] > scale[1] * aspect:
        scale[1] = scale[0] / aspect
    else:
        scale[0] = scale[1] * aspect
    src = np.zeros((3, 2), dtype=np.float32)
    src[0] = center
    src[1] = center + np.array([0.0, -0.5 * scale[0]], dtype=np.float32)
    d_src = src[0] - src[1]
    src[2] = src[1] + np.array([-d_src[1], d_src[0]], dtype=np.float32)
    dst = np.array([
        [dst_w * 0.5, dst_h * 0.5],
        [dst_w * 0.5, dst_h * 0.5 - 0.5 * dst_w],
        [dst_w * 0.5 - 0.5 * dst_w, dst_h * 0.5 - 0.5 * dst_w],
    ], dtype=np.float32)
    warp = cv2.getAffineTransform(src, dst)
    crop = cv2.warpAffine(image, warp, (dst_w, dst_h), flags=cv2.INTER_LINEAR)
    return crop, center, scale


def _rtmw_decode_coco17(simcc_x, simcc_y, centers, scales):
    """Decode SimCC logits (N, 17, W/H) to subpixel image coordinates and raw scores."""
    n, k, wx = simcc_x.shape
    wy = simcc_y.shape[2]
    px = np.argmax(simcc_x, axis=-1)
    py = np.argmax(simcc_y, axis=-1)
    idx_n = np.arange(n)[:, None]
    idx_k = np.arange(k)[None, :]
    score = 0.5 * (simcc_x[idx_n, idx_k, px] + simcc_y[idx_n, idx_k, py])
    ux = np.empty((n, k), dtype=np.float32)
    uy = np.empty((n, k), dtype=np.float32)
    for i in range(n):
        for j in range(k):
            ia, ib = max(0, int(px[i, j]) - 3), min(wx, int(px[i, j]) + 4)
            gx = np.exp((simcc_x[i, j, ia:ib] - simcc_x[i, j, px[i, j]]) * 4.0)
            ux[i, j] = float(np.sum(np.arange(ia, ib) * gx) / np.sum(gx)) * 0.5
            ja, jb = max(0, int(py[i, j]) - 3), min(wy, int(py[i, j]) + 4)
            gy = np.exp((simcc_y[i, j, ja:jb] - simcc_y[i, j, py[i, j]]) * 4.0)
            uy[i, j] = float(np.sum(np.arange(ja, jb) * gy) / np.sum(gy)) * 0.5
    w, h = _RTMW_INPUT_SIZE
    centers = np.asarray(centers, dtype=np.float32)
    scales = np.asarray(scales, dtype=np.float32)
    xy = np.stack([ux / w, uy / h], axis=-1) * scales[:, None, :] + centers[:, None, :] - 0.5 * scales[:, None, :]
    xy[score <= 0.0] = np.nan
    return xy.astype(np.float32), score.astype(np.float32)


def _open_rtmw_session(pose_onnx):
    """Create an ONNX Runtime session, preferring the project's CUDA runtime if available."""
    from rinkspace.storage import resolve_asset
    try:
        import torch  # Registers bundled CUDA/cuDNN DLLs before onnxruntime initializes CUDAExecutionProvider.
        _ = torch
    except ImportError:
        pass
    project_root = Path(__file__).resolve().parents[3]
    exmr_pkgs = resolve_asset(project_root, project_root / 'environments/body') / 'exmr_packages'
    if exmr_pkgs.is_dir() and str(exmr_pkgs) not in sys.path:
        sys.path.insert(0, str(exmr_pkgs))
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(
        str(pose_onnx),
        sess_options=opts,
        providers=[('CUDAExecutionProvider', {'device_id': 0}), 'CPUExecutionProvider'],
    )


def refine_poses_rtmw(registration, parent, output, pose_onnx, *, batch_size=32, flip_tta=True, shots=None):
    """Re-estimate COCO-17 body keypoints with top-down RTMW inside reviewed native athlete boxes.

    Preserves the exact reviewed bounding boxes, exposure clock, and full-frame candidate tables
    from `parent`, replacing only the low-accuracy detector's `raw` COCO-17 keypoints with
    calibrated top-down RTMW predictions.
    """
    from scipy.special import expit

    if parent.resolve() == output.resolve():
        raise ValueError('Pose refinement requires a separate output directory from box parent')
    record, pts, offsets, all_names = read_binding(registration)
    binding_hash = _sha256(registration)
    pose_hash = _sha256(pose_onnx)
    output.mkdir(parents=True, exist_ok=True)
    session = _open_rtmw_session(pose_onnx)
    inp_name = session.get_inputs()[0].name
    out_names = [v.name for v in session.get_outputs()]
    provider = session.get_providers()[0]
    selected_set = set(shots) if shots else None
    log(output, 'rtmw_pose_refine_start', shots=list(shots) if shots else list(all_names),
        provider=provider, flip_tta=bool(flip_tta), pose_model=str(pose_onnx),
        pose_model_sha256=pose_hash, registration_sha256=binding_hash)

    for shot, lo, hi in zip(all_names, offsets[:-1], offsets[1:], strict=True):
        if selected_set is not None and str(shot) not in selected_set:
            continue
        shot_pts = pts[lo:hi]
        src_path = parent / (str(shot) + '_pixels.npz')
        dst_path = output / src_path.name
        src_hash = _sha256(src_path)
        if dst_path.exists():
            with np.load(dst_path, allow_pickle=False) as existing:
                if (str(existing.get('pose_model_sha256', '')) == pose_hash
                        and str(existing.get('pose_parent_sha256', '')) == src_hash
                        and str(existing['registration_sha256']) == binding_hash
                        and np.array_equal(existing['pts'], shot_pts)):
                    log(output, 'rtmw_pose_cached', shot=str(shot), frames=len(shot_pts), path=str(dst_path))
                    continue
        with np.load(src_path, allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files}
        np.testing.assert_array_equal(data['pts'], shot_pts)
        if str(data['registration_sha256']) != binding_hash:
            raise ValueError(f'Parent pixel registration differs in {shot}')
        boxes = np.asarray(data['boxes'], dtype=np.float32)
        n = len(shot_pts)
        raw_out = np.full((n, 17, 3), np.nan, dtype=np.float32)
        raw_scores = np.full((n, 17), np.nan, dtype=np.float32)
        valid_box = np.isfinite(boxes).all(axis=1) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])

        pending_idx, pending_orig, pending_flip, pending_ctr, pending_sc = [], [], [], [], []

        def flush():
            if not pending_idx:
                return
            cnt = len(pending_idx)
            arr_o = np.stack(pending_orig, axis=0)
            if cnt < batch_size:
                arr_o = np.pad(arr_o, [(0, batch_size - cnt), (0, 0), (0, 0), (0, 0)], mode='edge')
            sx_o, sy_o = session.run(out_names, {inp_name: arr_o})
            sx = sx_o[:cnt, :17].copy()
            sy = sy_o[:cnt, :17].copy()
            if flip_tta:
                arr_f = np.stack(pending_flip, axis=0)
                if cnt < batch_size:
                    arr_f = np.pad(arr_f, [(0, batch_size - cnt), (0, 0), (0, 0), (0, 0)], mode='edge')
                sx_f, sy_f = session.run(out_names, {inp_name: arr_f})
                sx_f = sx_f[:cnt, :17, ::-1].copy()
                sy_f = sy_f[:cnt, :17].copy()
                for a, b in _COCO17_FLIP_PAIRS:
                    sx_f[:, [a, b]] = sx_f[:, [b, a]]
                    sy_f[:, [a, b]] = sy_f[:, [b, a]]
                sx = 0.55 * sx + 0.45 * sx_f
                sy = 0.55 * sy + 0.45 * sy_f
            xy, sc = _rtmw_decode_coco17(sx, sy, pending_ctr, pending_sc)
            conf = np.where(sc > 0.0, expit((sc - 3.55) / 0.80), 0.0).astype(np.float32)
            for k_loc, frame_i in enumerate(pending_idx):
                raw_out[frame_i, :, :2] = xy[k_loc]
                raw_out[frame_i, :, 2] = conf[k_loc]
                raw_scores[frame_i] = sc[k_loc]
            pending_idx.clear()
            pending_orig.clear()
            pending_flip.clear()
            pending_ctr.clear()
            pending_sc.clear()

        for i, (stamp, bgr) in enumerate(_official_frames(record['source']['path'], shot_pts)):
            if int(stamp) != int(shot_pts[i]):
                raise ValueError(f'Original exposure PTS mismatch in {shot}: {stamp} vs {shot_pts[i]}')
            if not valid_box[i]:
                continue
            crop, ctr, sc = _rtmw_top_down_crop(bgr, boxes[i])
            norm = ((crop.astype(np.float32) - _RTMW_MEAN) / _RTMW_STD).transpose(2, 0, 1)
            pending_idx.append(i)
            pending_orig.append(np.ascontiguousarray(norm, dtype=np.float32))
            if flip_tta:
                pending_flip.append(np.ascontiguousarray(norm[:, :, ::-1], dtype=np.float32))
            pending_ctr.append(ctr)
            pending_sc.append(sc)
            if len(pending_idx) == batch_size:
                flush()
        flush()

        data['detector_raw'] = data['raw']
        data['raw'] = raw_out
        data['raw_rtmw_score'] = raw_scores
        data['pose_model_path'] = str(pose_onnx)
        data['pose_model_sha256'] = pose_hash
        data['pose_flip_tta'] = np.bool_(flip_tta)
        data['pose_parent_pixels'] = str(src_path)
        data['pose_parent_sha256'] = src_hash
        write_packet(dst_path, **data)
        valid_kp = np.isfinite(raw_out[..., :2]).all(-1) & (raw_out[..., 2] >= 0.25)
        log(output, 'rtmw_pose_refined', shot=str(shot), frames=n, valid_boxes=int(valid_box.sum()),
            mean_valid_joints=round(float(valid_kp[valid_box].sum(1).mean()) if valid_box.any() else 0.0, 2),
            median_score=round(float(np.nanmedian(raw_scores)), 3) if valid_box.any() else 0.0,
            path=str(dst_path))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('registration',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('weights',type=Path)
    cli.add_argument('--review-events', type=Path, help='Source-bound athlete search regions to remeasure')
    cli.add_argument('--full-frame-inputs', type=Path, help='Original candidate packets for ROI review')
    cli.add_argument('--refine-pose-onnx', type=Path, help='Top-down RTMW ONNX model to re-estimate COCO-17 inside reviewed boxes')
    cli.add_argument('--box-source', type=Path, help='Directory containing reviewed sXX_pixels.npz boxes for --refine-pose-onnx')
    cli.add_argument('--batch-size', type=int, default=32)
    cli.add_argument('--no-flip-tta', action='store_true')
    cli.add_argument('--shots', nargs='*', default=None)
    args=cli.parse_args()
    if args.refine_pose_onnx is not None:
        if args.box_source is None:
            cli.error('--refine-pose-onnx requires --box-source')
        refine_poses_rtmw(
            args.registration.resolve(),
            args.box_source.resolve(),
            args.output.resolve(),
            args.refine_pose_onnx.resolve(),
            batch_size=args.batch_size,
            flip_tta=not args.no_flip_tta,
            shots=args.shots,
        )
    else:
        if (args.review_events is None) != (args.full_frame_inputs is None):
            cli.error('--review-events and --full-frame-inputs are used together')
        if args.review_events is None:
            measure(args.registration.resolve(),args.output.resolve(),args.weights.resolve())
        else:
            review_measurements(args.registration.resolve(), args.full_frame_inputs.resolve(),
                                args.output.resolve(), args.weights.resolve(), args.review_events.resolve())
