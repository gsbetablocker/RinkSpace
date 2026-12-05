"""Decode both streams, compare original-clock exposures and the surrounding picture."""
import argparse
import json
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from calibration.program_tracking.body_tracking.action_clip_input import _sha256
from calibration.program_tracking.body_tracking.body_review_overlay import draw_source_clock


def native_clock_similarity(frame, pts):
    # The common overlay places the time card 58 rows above the bottom edge.
    canvas = np.zeros((80, 239, 3), dtype=np.uint8)
    expected = draw_source_clock(canvas, pts, (1, 12800))[22:59, 28:239, 0] > 134
    luma = frame.planes[0]
    pixels = np.frombuffer(luma, np.uint8).reshape(luma.height, luma.line_size)
    actual = pixels[frame.height-58:frame.height-21, 28:239] > 134
    return float(np.count_nonzero(actual & expected) / max(1, np.count_nonzero(actual | expected)))


def sample_rows(ticks, shots, extra):
    rows = {}
    for shot in dict.fromkeys(shots):
        same = np.flatnonzero(shots == shot)
        rows[int(same[len(same)//2])] = str(shot)
    for stamp in extra:
        i = int(np.searchsorted(ticks, stamp))
        if i >= len(ticks) or ticks[i] != stamp:
            raise ValueError(f'Sample PTS {stamp} is outside the native clock')
        rows[i] = str(shots[i])
    return rows


def write_picture_sheets(folder, samples):
    folder.mkdir(exist_ok=True)
    pages = []
    for start in range(0, len(samples), 5):
        page = samples[start:start+5]
        image = np.full((len(page)*354, 1152, 3), 24, dtype=np.uint8)
        for i, (stamp, shot, source, annotation) in enumerate(page):
            y = i*354
            elapsed = stamp / 12800
            label = f'{int(elapsed//60):02}:{elapsed%60:06.3f}'
            for x, title in ((0, 'SOURCE'), (576, 'REPROJECTION')):
                cv2.putText(image, f'{shot.upper()}  {label}  {title}', (x+9, y+20),
                            cv2.FONT_HERSHEY_SIMPLEX, .52, (237, 237, 237), 1, cv2.LINE_AA)
            image[y+24:y+348, :576] = source
            image[y+24:y+348, 576:] = annotation
        path = folder / f'frames_{start//5+1:02d}.jpg'
        ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if not ok:
            raise IOError(path)
        data.tofile(path)
        pages.append(dict(path=str(path), sha256=_sha256(path),
                          samples=[dict(pts=s, shot=name) for s,name,*_ in page]))
    return pages


def check(source, movie, clockfile, out, *, standard_overlay=False, sample_dir=None, extra_samples=()):
    with np.load(clockfile) as p:
        ticks=p['pts']
        selected=sample_rows(ticks, p['shot_ids'], extra_samples) if sample_dir is not None else {}
        binding={k:str(p[k]) for k in ('parameter_sha256','overlay_renderer_sha256') if k in p}
    errors=[]
    glyph=[]
    pictures=[]
    with av.open(str(source)) as raw,av.open(str(movie)) as fitted:
        s=raw.streams.video[0]
        v=fitted.streams.video[0]
        assert (s.width,s.height)==(v.width,v.height)==(1920,1080)
        assert s.time_base==Fraction(1,12800)
        raw.seek(int(ticks[0]),stream=s)
        originals=(f for f in raw.decode(s) if f.pts>=ticks[0]); overlays=iter(fitted.decode(v))
        for i,pts in enumerate(ticks):
            a=next(originals);b=next(overlays)
            assert a.pts==pts
            if not i:start=b.pts*b.time_base
            assert b.pts*b.time_base-start==Fraction(int(pts-ticks[0]),12800)
            if i%41==0 or i==len(ticks)-1:
                # Remove the timestamp area. Original background and filmed subject remain full width.
                aa=a.reformat(width=240,height=135,format='gray').to_ndarray()[:118].astype(float)
                bb=b.reformat(width=240,height=135,format='gray').to_ndarray()[:118].astype(float)
                errors.append(float(np.abs(aa-bb).mean()))
            if standard_overlay:
                glyph.append(native_clock_similarity(b, int(pts)))
            if i in selected:
                original=a.reformat(width=576,height=324,format='bgr24').to_ndarray()
                overlay=b.reformat(width=576,height=324,format='bgr24').to_ndarray()
                pictures.append((int(pts),selected[i],original,overlay))
        assert next(overlays,None) is None
        audio=bool(fitted.streams.audio)
    record=dict(movie=str(movie),sha256=_sha256(movie),source=str(source),source_sha256=_sha256(source),first_pts=int(ticks[0]),
                last_pts=int(ticks[-1]),time_base=[1,12800],decoded_matching_clock=len(ticks),contains_audio=audio,
                paired_picture_checks=len(errors),mean_gray_abs_delta_p50_p95_max=np.percentile(errors,[50,95,100]).tolist(),
                **binding)
    if max(errors)>12:raise ValueError(record)
    if glyph:
        worst=int(np.argmin(glyph))
        record.update(visible_clock_checks=len(glyph), clock_glyph_iou_min=float(glyph[worst]),
                      clock_glyph_worst_pts=int(ticks[worst]))
        if glyph[worst] < .90:
            raise ValueError(f'Wrong source-clock glyph at original PTS {ticks[worst]}: {glyph[worst]:.3f}')
    if pictures:
        record['picture_sheets']=write_picture_sheets(sample_dir, pictures)
    pending=out.with_suffix('.pending.json')
    pending.write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    pending.replace(out)
    print({k:v for k,v in record.items() if k!='picture_sheets'},flush=True)
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source','movie','clock','out'):p.add_argument(key,type=Path)
    p.add_argument('--standard-overlay',action='store_true')
    p.add_argument('--sample-dir',type=Path)
    p.add_argument('--sample-pts',type=int,nargs='*',default=())
    a=p.parse_args();check(a.source,a.movie,a.clock,a.out,standard_overlay=a.standard_overlay,
                          sample_dir=a.sample_dir,extra_samples=a.sample_pts)
