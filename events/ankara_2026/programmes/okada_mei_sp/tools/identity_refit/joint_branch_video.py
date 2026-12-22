"""Compare alternative native 3D control trajectories at identical broadcast exposures."""
from fractions import Fraction
import av
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from joint_review import WORK, OBS, Model, SourceVideo, meta, label, paint, fit_tile, bounds, check_video, digest, write
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference


def run():
    base = WORK / 'named_delivery'
    models = [Model(base) for _ in range(3)]
    parent_hash = digest(base / 'candidate.npz')
    for branch, model in enumerate(models[1:], 1):
        curve = model.ref.absolute_curve
        pos, rot = curve.position_controls.copy(), curve.rotation_controls.copy()
        with np.load(base / f'branch_{branch}_body_controls.npz') as z:
            assert str(z['parent_sha256']) == parent_hash
            idx = z['control_ids']
            pos[idx], rot[idx] = z['position'], z['rotation']
        alt = AbsoluteMotionCurve(curve.knots, pos, rot, curve.edge_reference_quaternion)
        model.ref = absolute_reference(model.ref, alt)

    with np.load(WORK / 'support_branches_named_delivery.npz') as z:
        pts, conditioned, states = z['pts'], z['conditioned'], z['states']
    with np.load(base / 'modes.npz') as z:
        default = z['contact'].argmax(1)
    with np.load(OBS / 'body_track_source.npz') as z:
        uv = np.where(z['use'][..., None], z['uv'], np.nan)
    with np.load(OBS / 'shoe_occlusion_source.npz') as z:
        seen = z['visible'][:, :, None] & z['boundary_valid']
        shoe = np.where(seen[..., None], z['region'], np.nan).reshape(len(pts), -1, 2)
    keep = binary_dilation(conditioned, iterations=2)
    ids = np.flatnonzero(keep)
    np.testing.assert_array_equal(pts, models[0].ref.p['pts'])
    reader = SourceVideo(meta['source']['path'], (1,12800))
    path = base / 'support_alternatives.mp4'
    temp = path.with_suffix('.pending.mp4')
    names = ['腾空', '左支撑', '右支撑', '双支撑']
    with av.open(str(temp), 'w', options={'movflags':'+faststart'}) as dst:
        stream = dst.add_stream('libx264', rate=50)
        stream.width, stream.height = 1440, 720
        stream.pix_fmt = 'yuv420p'
        stream.options = {'crf':'16', 'preset':'veryfast'}
        for k in range(0, len(ids), 5):
            ix = ids[k:k+5]
            sets = [m.masks(ix) for m in models]
            for j, i in enumerate(ix):
                raw = reader.read(int(pts[i]))
                three = [m[j] for m in sets]
                y,x = np.where(np.logical_or.reduce([m>=2 for m in three]))
                points = np.vstack([shoe[i], np.stack([x,y],1)])
                full = bounds(np.vstack([points,uv[i]]),1.17,355/375,95)
                feet = bounds(points,1.3,355/230,25)
                page = Image.new('RGB',(1440,720),(22,29,36))
                context = '争议曝光' if conditioned[i] else '相邻曝光'
                label(page,(8,3),f'原片 {pts[i]/12800:.3f} 秒　{context}　｜　绿 人体　橙 左鞋　蓝 右鞋　玫红 钢刃',21)
                headers = ['原片','主轨 · '+names[default[i]],'解释一 · '+names[states[0,i]],'解释二 · '+names[states[1,i]]]
                for c, arr in enumerate([raw]+[paint(raw,m) for m in three]):
                    label(page,(360*c+5,38),headers[c],18)
                    im = Image.fromarray(arr)
                    page.paste(fit_tile(im,full,(355,375)),(360*c+2,72))
                    page.paste(fit_tile(im,feet,(355,230)),(360*c+2,461))
                frame = av.VideoFrame.from_ndarray(np.asarray(page),format='rgb24')
                frame.pts, frame.time_base = k+j, Fraction(1,50)
                for pkt in stream.encode(frame):
                    dst.mux(pkt)
        for pkt in stream.encode():
            dst.mux(pkt)
    reader.close()
    check_video(temp,np.arange(len(ids))*256)
    temp.replace(path)
    write(base/'support_alternatives.json',dict(path=str(path),candidate=parent_hash,
          sha256=digest(path),source_pts=pts[ids].tolist(),source_time_base=[1,12800],
          disputed_exposures=int(conditioned.sum()),total_with_flanks=len(ids)))


if __name__ == '__main__':
    run()
