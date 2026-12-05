"""Render native-source reprojections of a contiguous body and two-skate seed."""
import argparse
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from .action_clip_input import _official_frames
from .body_prior import SMPLX_MODEL
from .programme_seed import read_binding


def render(registration, packets, destination, *, version='3D SEED'):
    record, clock, _, _ = read_binding(registration)
    with np.load(SMPLX_MODEL) as model:
        parents=model['kintree_table'][0].astype(int)
    rows=[]
    for path in packets:
        with np.load(path) as z:
            for key in ('source','camera'):
                if str(z[key+'_sha256'])!=record[key]['sha256']:
                    raise ValueError(key+' mismatch')
            if not np.isfinite(z['joint55_uv']).all() or not np.isfinite(z['skate6_uv']).all():
                raise ValueError('Nonfinite review projection')
            rows.extend(zip(z['pts'],z['joint55_uv'],z['skate6_uv']))
    pts=np.asarray([r[0] for r in rows])
    if not np.all(np.diff(pts)==256) or not np.all(np.isin(pts,clock)):
        raise ValueError('Review requires one contiguous native 50 Hz interval')
    pending=destination.with_suffix('.pending.mp4')
    with av.open(str(pending),'w') as writer:
        stream=writer.add_stream('libx264',rate=50)
        stream.width,stream.height,stream.pix_fmt=1920,1080,'yuv420p'
        stream.options={'crf':'17','preset':'veryfast'}
        for idx,((p,bgr),(_,body,feet)) in enumerate(zip(_official_frames(record['source']['path'],pts),rows)):
            body=np.rint(body).astype(int)
            for j in range(1,len(parents)):
                cv2.line(bgr,tuple(body[parents[j]]),tuple(body[j]),(54,207,155),1,cv2.LINE_AA)
            for q in body:
                cv2.circle(bgr,tuple(q),2,(45,255,200),1,cv2.LINE_AA)
            for nodes,colour in zip(feet,[(25,170,255),(245,160,25)]):
                nodes=np.rint(nodes).astype(int)
                for chain in ([0,1,2,0],[2,3],[1,5],[3,4,5]):
                    cv2.polylines(bgr,[nodes[chain]],False,colour,1,cv2.LINE_AA)
                for q in nodes:
                    cv2.circle(bgr,tuple(q),2,colour,1,cv2.LINE_AA)
            sec=p/12800
            label=f'SOURCE {int(sec//60):02d}:{sec%60:06.3f}   PTS {p}   {version}'
            cv2.putText(bgr,label,(30,1043),0,.8,(0,0,0),4,cv2.LINE_AA)
            cv2.putText(bgr,label,(30,1043),0,.8,(255,255,255),1,cv2.LINE_AA)
            frame=av.VideoFrame.from_ndarray(bgr,format='bgr24')
            frame.pts,frame.time_base=idx,Fraction(1,50)
            for packet in stream.encode(frame):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)
    with av.open(str(pending)) as check:
        if sum(1 for _ in check.decode(video=0))!=len(rows):
            raise ValueError('Incomplete encoded review')
    pending.replace(destination)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('registration',type=Path)
    cli.add_argument('destination',type=Path)
    cli.add_argument('packets',type=Path,nargs='+')
    a=cli.parse_args()
    render(a.registration,a.packets,a.destination)
