"""Read the two actual runners on the programme clock and render each track independently."""
import argparse
import json
from fractions import Fraction
from pathlib import Path

import av
import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from runner_image_review import WORK, digest, write
from review_storage import after_blade_movies, review_commit, file_lock

PARENT = WORK / 'visible_programme'
OUT = WORK / 'blade_motion'
SIDES = ['left', 'right']
MATERIAL = ['tail', 'middle', 'pick']
COLORS = ['#087b9e', '#b74322']


def sample(model, times):
    points, lines = [], []
    for block in np.array_split(times, (len(times) + 191) // 192):
        pose = model(block)
        line = pose['running_edges_m'].mean(axis=2)
        points.append(np.stack([line[:, :, 0], line[:, :, line.shape[2] // 2], pose['toe_pick_m']], axis=2))
        lines.append(line[:, :, ::5])
    return np.concatenate(points), np.concatenate(lines)


def quantiles(values):
    if not len(values):
        return dict(count=0)
    return dict(count=int(len(values)), **dict(zip(['median', 'p95', 'maximum'],
                np.round(np.percentile(values, [50, 95, 100]), 4).tolist())))


def by_side(points, mask):
    velocity = np.diff(points, axis=0) / .02
    change = np.linalg.norm(np.diff(velocity, axis=0), axis=-1)
    backwards = ((velocity[:-1] * velocity[1:]).sum(axis=-1) < 0)
    speed = np.linalg.norm(velocity, axis=-1)
    moving = np.minimum(speed[:-1], speed[1:]) > .5
    out = {}
    for f, side in enumerate(SIDES):
        rows = mask[:, f]
        out[side] = {k: quantiles(change[rows, f, j]) for j, k in enumerate(MATERIAL)}
        out[side]['midpoint_reversals'] = int((backwards & moving)[rows, f, 1].sum())
        out[side]['midpoint_moving_triplets'] = int(moving[rows, f, 1].sum())
        out[side]['midpoint_speed_mps'] = quantiles(speed[1:][rows, f, 1])
    return out


def inspect(prior=PARENT):
    with np.load(PARENT/'feet_fit.npz') as z:
        shots = z['shot']
    with np.load(OUT/'modes.npz') as z:
        t = z['pts'] / 12800.
        support = z['conditional_foot'].copy()
    support[t <= 23.96] = True
    np.testing.assert_allclose(np.diff(t), .02, atol=1e-12, rtol=0)
    all_rows = np.ones((len(t)-2, 2), bool)
    masks = dict(all=all_rows, support=support[:-2] & support[1:-1] & support[2:],
                 free=~(support[:-2] | support[1:-1] | support[2:]))
    masks['transition'] = ~(masks['support'] | masks['free'])
    masks['cut'] = all_rows & (shots[:-2] != shots[2:])[:, None]
    for s in np.unique(shots):
        masks[str(s)] = all_rows & ((shots[:-2] == s) & (shots[2:] == s))[:, None]
    for label, a, b in [('3F',48.24,48.70), ('3T',49.64,50.02), ('2A',77.76,78.14), ('3Lz',117.32,117.70)]:
        masks[label] = all_rows & ((t[:-2] >= a) & (t[2:] <= b))[:,None]
    timeline=Path(__file__).resolve().parents[2]/'action_timeline_1119.json'
    actions=json.loads(timeline.read_text(encoding='utf8'))['phases']
    pts=np.rint(t*12800).astype('i8')
    series = {}
    report = dict(source_seconds=t[[0,-1]].tolist(), source_exposures=len(t), shot_count=len(np.unique(shots)),
                  point_order=MATERIAL, units='norm of change in consecutive 20ms velocity vectors, model m/s',
                  reversal_definition='obtuse angle between successive midpoint velocity vectors when both exceed 0.5 model m/s')
    for tag, folder in [('previous', prior), ('current', OUT)]:
        model = BladeTrajectory(folder/'trajectory.npz')
        assert model.native_hash == digest(folder/'candidate.npz')
        p, line = sample(model, t)
        assert np.isfinite(p).all() and np.isfinite(line).all()
        series[tag] = p
        table = {k:by_side(p, mask) for k, mask in masks.items()}
        action_rows=[]
        for action in actions:
            chosen=np.flatnonzero((pts>=action['first_pts'])&(pts<action['stop_pts_exclusive']))
            action_rows.append(dict(id=action['id'],action=action['action'],source_exposures=len(chosen),
                               source_seconds=t[chosen[[0,-1]]].tolist() if len(chosen) else [],
                               change=by_side(p[chosen],np.ones((max(0,len(chosen)-2),2),bool))))
        phases = {}
        for dt in [.005, .010, .015]:
            extra, _ = sample(model, t[:-1]+dt)
            phases[str(dt)] = by_side(extra, all_rows[:-1])
        report[tag] = dict(sha256=model.native_hash, by_interval=table,by_action=action_rows,
                           between_exposures=phases, total_midpoint_path_model_m=np.linalg.norm(
                           np.diff(p[:,:,1],axis=0),axis=-1).sum(axis=0).tolist())
    pending=OUT/'blade_paths.pending.npz'
    np.savez_compressed(pending, source_seconds=t, shot=shots, support=support,
                        previous=series['previous'], current=series['current'], current_line=line,
                        previous_sha256=report['previous']['sha256'], current_sha256=report['current']['sha256'])
    pending.replace(OUT/'blade_paths.npz')
    write(OUT/'blade_motion_review.json', report)
    plots(t, shots, series)
    print(json.dumps({k:report[k]['by_interval']['all'] for k in series},indent=1),flush=True)


def plots(t, shots, series):
    fig, axes = plt.subplots(2,1,figsize=(15,6.6),sharex=True,sharey=True,layout='constrained')
    bins = np.arange(t[0], t[-1]+.5, .5)
    for f, ax in enumerate(axes):
        for k, color in [('previous','#93979c'),('current',COLORS[f])]:
            delta = np.linalg.norm(np.diff(series[k][:,f,1],n=2,axis=0),axis=-1)/.02
            ends = t[1:-1].searchsorted(bins)
            values = [np.percentile(delta[a:b],[50,95]) for a,b in zip(ends,ends[1:])]
            mid, upper = np.asarray(values).T
            ax.fill_between(bins[:-1]+.25, mid, upper, color=color,alpha=.24)
            ax.plot(bins[:-1]+.25, mid,color=color,lw=1,label=k)
        for i in np.flatnonzero(shots[1:]!=shots[:-1])+1:
            ax.axvline(t[i],color='#696969',alpha=.34,lw=.7)
        ax.set(title=SIDES[f].title()+' blade midpoint',ylabel='Velocity change (m/s)')
        ax.grid(axis='y',alpha=.2)
        ax.legend(loc='upper right',ncol=2)
    axes[-1].set(xlabel='Original broadcast time (s)',xlim=(t[0],t[-1]),ylim=(0,None))
    fig.suptitle('Entire programme  |  20 ms velocity change, median and 95th percentile in every 0.5 s')
    fig.savefig(OUT/'blade_motion_full.png',dpi=125)
    plt.close(fig)
    groups=sorted(np.unique(shots),key=lambda s:np.flatnonzero(shots==s)[0])
    fig, axes=plt.subplots(3,6,figsize=(16,8),layout='constrained')
    for j,s in enumerate(groups):
        indices=np.flatnonzero(shots==s)
        i=indices[len(indices)//2]
        ix=np.arange(max(indices[0],i-15),min(i+16,indices[-1]+1))
        for f in range(2):
            ax=axes[j//3,2*(j%3)+f]
            for k,color in [('previous','#959ba0'),('current',COLORS[f])]:
                p=series[k][ix,f,1,:2]-series['current'][i,f,1,:2]
                ax.plot(*p.T,'.-',color=color,lw=1,ms=2)
            ax.set_aspect('equal',adjustable='datalim')
            ax.set(title=f'{SIDES[f]}   {t[i]:.2f} s')
            ax.grid(alpha=.2)
    fig.suptitle('Blade midpoint in the rink XY plane (m)  |  middle 0.6 s of each of the nine shots')
    fig.savefig(OUT/'blade_motion_xy.png',dpi=110)
    plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(12,9),layout='constrained',sharex=True,sharey=True)
    for f,ax in enumerate(axes):
        path=series['current'][:,f,1,:2]
        segments=np.stack((path[:-1],path[1:]),axis=1)
        track=LineCollection(segments,cmap='viridis',norm=plt.Normalize(t[0],t[-1]),linewidth=.95)
        track.set_array(t[:-1]);ax.add_collection(track);ax.update_datalim(path);ax.autoscale_view()
        ax.set_aspect('equal',adjustable='box')
        ax.set(title=SIDES[f].title()+' blade midpoint',ylabel='Rink Y (model m)')
        ax.grid(alpha=.2)
    axes[-1].set_xlabel('Rink X (model m)')
    fig.colorbar(track,ax=axes,label='Original broadcast time (s)',shrink=.82)
    fig.savefig(OUT/'both_blade_paths.png',dpi=125)
    plt.close(fig)


def movie(f, path):
    side=SIDES[f]
    with np.load(OUT/'blade_paths.npz') as z:
        t=z['source_seconds']
        points=z['current']
        p=points[:,f]
        line=z['current_line'][:,f]
        model=str(z['current_sha256'])
    # Keep the recent arc in frame with fixed scale and rink axes.
    middle=p[:,1,:2]
    center=gaussian_filter1d(.5*(middle+middle[np.maximum(0,np.arange(len(t))-38)]),6.,axis=0,mode='nearest')
    center=middle+np.clip(center-middle,[-4.30,-1.35],[4.30,1.35])
    if np.any(np.abs(p[:,:,:2]-center[:,None])>np.array([463,168])/94.):
        raise ValueError('A current blade node lies outside the viewport')
    assert model==digest(OUT/'candidate.npz')
    base=Image.new('RGB',(960,640),(244,246,246))
    draw=ImageDraw.Draw(base)
    font='C:/Windows/Fonts/msyh.ttc'
    draw.text((22,8),['左刀','右刀'][f]+'　冰场俯视',font=ImageFont.truetype(font,27),fill='#172c36')
    draw.text((22,55),'冰场坐标随刀平移　每格 0.5 米　保留最近 1 秒',font=ImageFont.truetype(font,16),fill='#34434a')
    draw.text((22,438),'刀上三个材料点的高度　最近 2 秒　单位为模型米',font=ImageFont.truetype(font,16),fill='#34434a')
    draw.text((60,614),'−2 秒',font=ImageFont.truetype(font,13),fill='#34434a')
    draw.text((483,614),'−1 秒',font=ImageFont.truetype(font,13),fill='#34434a')
    draw.text((902,614),'当前',font=ImageFont.truetype(font,13),fill='#34434a')
    colors=[(181,103,35),(95,144,13),(47,99,211)]
    for j,label in enumerate(['刀尾','刃中','刀齿']):
        color=colors[j]
        draw.ellipse((538+82*j,60,548+82*j,70),fill=color[::-1])
        draw.text((554+82*j,52),label,font=ImageFont.truetype(font,15),fill='#283840')
    template=cv2.cvtColor(np.asarray(base),cv2.COLOR_RGB2BGR)
    ppm=94.
    zlo=np.floor(min(-.05,points[...,2].min())*4)/4
    zhi=np.ceil(max(.51,points[...,2].max())*4)/4
    def zpix(z):
        return np.rint(611-(np.asarray(z)-zlo)*130/(zhi-zlo)).astype('i4')
    window=path.with_suffix('.part.mp4')
    with av.open(str(window),'w') as out:
        stream=out.add_stream('libx264',rate=50)
        stream.width,stream.height=960,640
        stream.pix_fmt='yuv420p'
        stream.options={'preset':'veryfast','crf':'18','threads':'2'}
        for i,sec in enumerate(t):
            im=template.copy()
            roi=im[85:424,16:944]
            roi[:]=(250,251,251)
            def xy(a):
                return np.rint((a-center[i])*[ppm,-ppm]+[464,169]).astype('i4')
            for axis in range(2):
                radius=(5.1,1.95)[axis]
                ticks=np.arange(np.floor((center[i,axis]-radius)*2)/2,center[i,axis]+radius,.5)
                for tick in ticks:
                    v=int(round((tick-center[i,axis])*(ppm,-ppm)[axis]+(464,169)[axis]))
                    col=(210,217,218) if tick.is_integer() else (231,234,235)
                    if axis==0:
                        cv2.line(roi,(v,0),(v,339),col)
                        if tick.is_integer():cv2.putText(roi,f'{tick:.0f}',(v+3,17),0,.38,(128,132,130),1,cv2.LINE_AA)
                    else:
                        cv2.line(roi,(0,v),(928,v),col)
                        if tick.is_integer():cv2.putText(roi,f'{tick:.0f}',(3,v-3),0,.38,(128,132,130),1,cv2.LINE_AA)
            for level in np.arange(0,zhi+.01,.5):
                v=int(zpix(level));cv2.line(im,(59,v),(937,v),(147,158,164) if level==0 else (217,221,223))
                cv2.putText(im,f'{level:.2f}',(5,v+3),0,.4,(96,97,100),1,cv2.LINE_AA)
            lo=max(0,i-100)
            xx=np.rint(936+(np.arange(lo,i+1)-i)*8.70).astype('i4')
            for j,color in enumerate(colors):
                trail=xy(p[max(0,i-50):i+1,j,:2])
                cv2.polylines(roi,[trail],False,color,2,cv2.LINE_AA)
                elev=np.stack([xx,zpix(p[lo:i+1,j,2])],1)
                cv2.polylines(im,[elev],False,color,2,cv2.LINE_AA)
            cv2.polylines(roi,[xy(np.vstack([line[i],p[i,2]])[:,:2])],False,(46,42,40),4,cv2.LINE_AA)
            for j,color in enumerate(colors):cv2.circle(roi,tuple(xy(p[i,j,:2])),4,color,-1,cv2.LINE_AA)
            cv2.putText(im,f'{sec:7.3f} s',(708,38),0,.8,(44,45,47),2,cv2.LINE_AA)
            frame=av.VideoFrame.from_ndarray(im,format='bgr24')
            frame.pts=i;frame.time_base=Fraction(1,50)
            for packet in stream.encode(frame):out.mux(packet)
        for packet in stream.encode():out.mux(packet)
    with av.open(str(window)) as source:
        v=source.streams.video[0]
        if (v.width,v.height,v.average_rate)!=(960,640,50):
            raise ValueError('Unexpected blade review stream')
        clock=np.array([float(x.pts*x.time_base) for x in source.decode(v)])
        np.testing.assert_allclose(clock,t-t[0],atol=1.e-9,rtol=0)
    window.replace(path)
    return dict(path=str(path),sha256=digest(path),source_seconds=t[[0,-1]].tolist(),frames=len(t),candidate=model)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--movies',action='store_true')
    parser.add_argument('--model',type=Path,default=OUT)
    parser.add_argument('--parent',type=Path,default=PARENT)
    args=parser.parse_args()
    OUT=args.model
    if args.movies:
        cv2.setNumThreads(1)
        OUT=OUT.resolve()
        with file_lock(OUT / ".review-render.lock"):
            pending={s:OUT/(s+'_blade.pending.mp4') for s in SIDES}
            pair={s:movie(i,pending[s]) for i,s in enumerate(SIDES)}
            if any(row['candidate']!=digest(OUT/'candidate.npz') for row in pair.values()):
                raise ValueError('Fitted parameter changed during blade review')
            with review_commit(OUT):
                for side,file in pending.items():
                    dest=OUT/(side+'_blade.mp4')
                    file.replace(dest)
                    pair[side]['path']=str(dest)
                write(OUT/'blade_movies.json',pair)
                after_blade_movies(OUT,pair)
    else:
        inspect(args.parent)
