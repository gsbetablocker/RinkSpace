"""Follow the supporting skate in native film independently of the skeleton."""
import json

import cv2
import numpy as np
from scipy.ndimage import median_filter

from .action_clip_input import _official_frames, _sha256
from .programme_seed import write_packet


def measure(reg,initial,marks_path):
    record=json.loads(reg.read_text(encoding='utf8'))
    marks=json.loads(marks_path.read_text(encoding='utf8'))
    with np.load(initial.with_suffix('')/'fixed_scene_tracks.npz') as z:
        if str(z['source_sha256'])!=marks['source_sha256'] or marks['source_sha256']!=record['source']['sha256']:
            raise ValueError('Source film mismatch')
        stamps=z['pts']; maps=z['transform']; refs=z['reference_pts']
    with np.load(initial) as z: pts=z['pts']
    with np.load(initial.parent/(initial.stem+'_phase.npz')) as z:phase=z['phase']
    target=np.zeros((len(pts),2,2));trust=np.zeros((len(pts),2))
    cv2.setNumThreads(2)
    for event in marks['spins']:
        a,b=event['range'];frames=np.flatnonzero((pts/12800>=a)&(pts/12800<=b))
        times=pts[frames]/12800
        h=refs[np.argmin(abs(stamps/12800-np.mean([a,b])))]
        take=refs==h
        H=np.stack([np.interp(pts[frames],stamps[take],v) for v in maps[take].reshape(-1,9).T],1).reshape(-1,3,3)
        inv=np.linalg.inv(H);mix=np.interp(times,event['support_times'],event['right_weight'])
        for side,label in enumerate(('left','right')):
            rows=[r for r in marks['rows'] if r['role']=='fit' and r['side']==label and a<=r['pts']/12800<=b]
            if not rows:continue
            indices=np.searchsorted(pts[frames],[r['pts'] for r in rows]);uv=np.array([r['uv'] for r in rows])
            fixed=(H[indices]@np.c_[uv,np.ones(len(uv))][:,:,None])[:,:2,0]
            guide=np.stack([np.interp(times,times[indices],col) for col in fixed.T],1)
            native=(inv@np.c_[guide,np.ones(len(guide))][:,:,None])[:,:2,0]
            # The camera can pan faster than the spacing of two marked
            # exposures. Localise the search from the visible supporting shoe
            # in that very exposure, calibrating the sole-to-steel offset
            # only on the training annotations of this support episode.
            for file in sorted((initial.parents[1]/'subject_review').glob('s??_limbs.npz')):
                with np.load(file) as z:
                    if z['pts'][0]<=pts[frames[0]] and z['pts'][-1]>=pts[frames[-1]]:
                        index=np.searchsorted(z['pts'],pts[frames]);shoe=z['whole'][index,17+3*side:20+3*side];break
            else:raise ValueError('Missing native foot landmarks')
            boot=.25*(shoe[:,0,:2]+shoe[:,1,:2])+.5*shoe[:,2,:2]
            good=(shoe[:,:,2].min(1)>1.65)&np.isfinite(boot).all(1)
            anchors=indices[good[indices]]
            if len(anchors)>=3:
                delta=uv[good[indices]]-boot[anchors]
                measured=np.array([np.median(delta[np.argsort(abs(times[anchors]-tt))[:6]],axis=0) for tt in times])
                near=boot+measured
                plausible=good & (np.linalg.norm(near-native,axis=1)<200)
                native[plausible]=near[plausible]
            active=(mix>.85) if side else (mix<.15)
            # Only native grey crops are retained. Original blade readings
            # provide the origin of each template; the solver never supplies it.
            radius=95
            corners=np.clip(np.rint(native).astype(int)-[radius,radius],[0,0],[1919-2*radius,1079-2*radius])
            imgs=[]
            for (stamp,frame),idx in zip(_official_frames(record['source']['path'],pts[frames]),range(len(frames))):
                if stamp!=pts[frames[idx]]:raise ValueError('Source time mismatch')
                x,y=corners[idx];imgs.append(cv2.cvtColor(frame[y:y+2*radius+1,x:x+2*radius+1],cv2.COLOR_BGR2GRAY))
            offsets=np.array([34,55]);size=np.array([69,69])
            templates=[]
            for idx,read in zip(indices,uv):
                x,y=read-corners[idx]-offsets
                template=imgs[idx][y:y+size[1],x:x+size[0]]
                if template.shape!=tuple(size) or np.std(template)<2:raise ValueError('Invalid supporting boot template')
                templates.append(template)
            lookup=dict(zip(indices,uv));phase_obs=phase[frames]
            for idx in np.flatnonzero(active):
                if idx in lookup:
                    target[frames[idx],side]=lookup[idx];trust[frames[idx],side]=1;continue
                dis=np.abs(times[indices]-times[idx])
                yaw=1-np.cos(phase_obs[indices]-phase_obs[idx])
                order=np.argsort(dis+.40*np.nan_to_num(yaw,nan=.5))[:8]
                votes=[];weights=[]
                for k in order:
                    corr=cv2.matchTemplate(imgs[idx],templates[k],cv2.TM_CCOEFF_NORMED)
                    yy,xx=np.mgrid[:corr.shape[0],:corr.shape[1]]
                    loc=native[idx]-corners[idx]-offsets
                    distance=(xx-loc[0])**2+(yy-loc[1])**2
                    score=corr-.09*distance/32**2
                    y,x=np.unravel_index(score.argmax(),score.shape)
                    quality=corr[y,x]
                    if quality<.44:continue
                    votes.append(np.array([x,y])+offsets+corners[idx])
                    weights.append(np.exp((quality-.75)*14-dis[k]/2))
                if votes:
                    votes=np.asarray(votes);weights=np.asarray(weights)
                    # Agreement between different source poses prevents ice
                    # reflections or an approaching free foot stealing the track.
                    dist=np.linalg.norm(votes[:,None]-votes[None],axis=2)
                    consensus=np.exp(-.5*(dist/8)**2)@weights
                    leader=consensus.argmax()
                    ww=weights*np.exp(-.5*(dist[leader]/8)**2)
                    value=np.average(votes,weights=ww,axis=0)
                    confidence=np.clip(ww.sum()/weights.sum(),0,1)*min(1.,.3+ww.sum()/4)
                else:value=native[idx];confidence=.12
                target[frames[idx],side]=value;trust[frames[idx],side]=confidence
            select=frames[active];xy=target[select,side]
            # Downweight individual template switches without flattening the
            # revolutions. Their final positions are still fitted to the film.
            sm=median_filter(xy,size=(3,1),mode='nearest')
            trust[select,side]*=np.exp(-.5*(np.linalg.norm(xy-sm,axis=1)/9)**2)
    dest=initial.with_suffix('')/'support_templates.npz'
    write_packet(dest,pts=pts,uv=target,quality=trust,marks_sha256=_sha256(marks_path),source_sha256=marks['source_sha256'])
    return dest
