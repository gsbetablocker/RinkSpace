"""Source-only development evidence for comparing full-duration motion proposals.

Do not load new final-check pixels here. Machine points, inherited tracks and
historical manual material are distinct families. Missing observations stay absent.
"""
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .action_clip_input import _sha256
from .paired_film import FilmClock,measure,read_marks
from .programme_world_review import segment_error
from .rebuild_exposure_body import moving_projection


def visible_edges(valid,shots):
    pair=valid[1:]&valid[:-1]
    same=(shots[1:]==shots[:-1]).reshape((-1,)+(1,)*(valid.ndim-1))
    return np.concatenate([np.zeros_like(valid[:1]),pair&same])


def load(path) -> dict:return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def project(m,cam,ii,proxies):
    scale=cam.info['metres_per_scene_unit'];chunks=[]
    for a in range(0,len(ii),128):
        ix=ii[a:a+128];t=m.times[ix];tau=cam.readout_times(ix);samples=[]
        for weight in (-.5,0,.5):
            s=m(np.clip(t+weight*tau,m.times[0],m.times[-1]));j=s['joints'];g=s['skates']
            extra=[j[:,15]+s['rotations'][:,15]@np.asarray(v['head_offset_m']) for v in proxies.values()]
            samples.append(np.concatenate([j[:,:22],g.reshape(len(ix),12,3),np.stack(extra,axis=1)],axis=1)/scale)
        chunks.append(moving_projection(cam,np.stack(samples,axis=1),ix)['uv'])
    return np.concatenate(chunks)


class Evidence:
    def __init__(self,folder,registration,film_manifest,old_pairs,protected,events,pts,cam,base):
        self.cam=cam;self.parent=base;self.tick=pts;self.shots=cam.shot_ids;self.valid=~protected.copy();self.clock=FilmClock(pts,base.packet['time_base'],self.shots)
        if load(old_pairs)['source_sha256']!=str(base.packet['source_sha256']):raise ValueError('Different previous pair film')
        spec=load(film_manifest);self.proxies=spec['proxies'];self.rows=[];self.hashes={}
        source=str(base.packet['source_sha256']);self.xy={};self.line={};self.uvtrack={}
        self.raw=np.zeros((len(pts),133,3));self.board=np.zeros(len(pts),bool);self.crop=np.zeros(len(pts),bool)
        t=base.times;n=len(t);self.machine_line=np.zeros((n,2,5,2));self.machine_ok=np.zeros((n,2),bool)
        for row in events.get('lower_body_crop',[]):
            if row.get('both_boots_below_image'):
                a,b=row['range'];self.crop|=(t>=a)&(t<=b)
        for row in events.get('footwear_appearance',{}).get('near_board',[]):
            a,b=row['anchors'][0][0],row['anchors'][-1][0];self.board|=(t>=a)&(t<=b)&(self.shots==row['shot'])
        for shot in dict.fromkeys(self.shots):
            ix=np.flatnonzero(self.shots==shot);path=folder/'subject_review'/(shot+'_limbs.npz')
            self.hashes[str(path)]=_sha256(path)
            with np.load(path) as f:
                np.testing.assert_array_equal(pts[ix],f['pts'])
                if str(f['source_sha256'])!=source:raise ValueError('Wrong pose film')
                self.raw[ix]=f['whole']
            path=folder/shot/'shoe_evidence/tracks.json';tr=load(path);self.hashes[str(path)]=_sha256(path)
            if tr['camera_or_body_projection_used'] or tr['contact_feedback']:raise ValueError('Not original image tracks')
            np.testing.assert_array_equal([r['pts'] for r in tr['rows']],pts[ix]);np.testing.assert_array_equal(tr['source_time_base'],base.packet['time_base'])
            for i,row in zip(ix,tr['rows']):
                if not self.valid[i] or self.board[i] or self.crop[i]:continue
                feet=self.raw[i,17:23].reshape(2,3,3);centre=feet[:,:,:2].mean(1);size=np.linalg.norm(feet[:,0,:2]-feet[:,2,:2],axis=1)
                if not np.isfinite(feet).all() or np.any(feet[:,:,2]<2.5):continue
                for obs in row['feet']:
                    if obs['status']!='tracked_candidate' or not (obs.get('image_flow_incoming') and obs.get('image_flow_outgoing')):continue
                    if obs.get('reacquired_after_gap') or obs.get('source_edge_contrast',0)<12:continue
                    line=np.asarray(obs['curve_uv']);dist=np.linalg.norm(centre-line.mean(0),axis=1);s=int(np.argmin(dist))
                    if s not in obs.get('navigation_labels',[]) or dist[s]>max(8.,.65*size[s]) or dist[1-s]<dist[s]+max(9.,.45*size[s]):continue
                    if np.linalg.norm(line[-1]-line[0])<6 or self.machine_ok[i,s]:continue
                    self.machine_line[i,s]=line[np.linspace(0,len(line)-1,5).astype(int)];self.machine_ok[i,s]=True
        # These camera-blind image tracks have a corroborated side hypothesis, not a human-confirmed side.
        pair=visible_edges(self.machine_ok,self.shots);self.machine_ok&=pair&np.r_[pair[1:],np.zeros_like(pair[:1])]
        for name in ('named_steel_flow','spin_point_tracks','free_boot_flow'):
            path=folder/'subject_review'/(name+'.npz');self.hashes[str(path)]=_sha256(path)
            with np.load(path) as z:
                np.testing.assert_array_equal(z['pts'],pts)
                if str(z['source_sha256'])!=source:raise ValueError('Wrong tracked film')
                if 'curve' in z:self.line[name]=(z['curve'],z['line_quality'] if 'line_quality' in z else z['quality'])
                if 'uv' in z:self.uvtrack[name]=(z['uv'],z['quality'])
        for entry in spec['sources']:
            kind=entry['kind'];p=({'registration':registration.parent,'manifest':film_manifest.parent}[entry['base']])/entry['path']
            if kind=='wholebody':continue
            if _sha256(p)!=entry['sha256']:raise ValueError('Previous manual material changed')
            self.hashes[str(p)]=entry['sha256'];doc=load(p)
            if doc['source_sha256']!=source:raise ValueError('Wrong original for manual marks')
            rows,_=read_marks(kind,doc,self.clock);self.rows.extend(rows)
        def extra(path):
            doc=load(path)
            if doc['source_sha256']!=source:raise ValueError('Different manual film')
            self.hashes[str(path)]=_sha256(path);return doc
        # Additional explicit photographed segments and named wrist/elbow points, no inferred foot contact.
        for p in registration.parent.glob('body_skate_samples_*.json'):
            d=extra(p)
            for k,row in enumerate([*d['samples'],*d.get('reviewed_source',{}).get('additional',[]),*d.get('full_fit',[])]):
                if 'segment' not in row:continue
                self.rows.append(dict(pts=row['pts'],shot=row['shot'],op='rail',landmark='visible_steel',keys=[row['foot']+'_rail'],source=row['segment'],dataset='manual_steel',source_row=str(k)))
        for p in registration.parent.glob('body_arm_*.json'):
            d=extra(p)
            for win in d.get('windows',[]):
                for row in win.get('observations',[]):
                    if 'uv' not in row or row.get('occluded_radius_px') or row.get('joint') not in (18,19,20,21):continue
                    name=('left_elbow','right_elbow','left_wrist','right_wrist')[row['joint']-18]
                    self.rows.append(dict(pts=row['pts'],shot=win['shot'],op='point',landmark=name,keys=[name],source=row['uv'],dataset='manual_arm',source_row=p.name))
        self.rows=[x for x in self.rows if self.valid[self.clock.index(x['pts'],x['shot'])] and self.valid[self.clock.index(x.get('end_pts',x['pts']))]]
        self.extra_pairs=[row for row in load(old_pairs)['pairs'] if row['marks'] and all(self.valid[self.clock.index(p,row['shot'])] for p in row['ticks'])];self.associations={}
        self.indices=np.flatnonzero(self.valid)

    def errors(self,m):
        """All groups keep identical source row order across proposals; no nearest-foot rematching."""
        if m is not self.parent and not self.associations:raise ValueError('Freeze unordered associations on the baseline first')
        pts=self.tick;valid=self.valid;shots=self.shots
        uv=np.full((len(pts),34+len(self.proxies),2),np.nan);uv[self.indices]=project(m,self.cam,self.indices,self.proxies)
        g=uv[:,22:34].reshape(-1,2,6,2);boots=g[:,:,:3].mean(2);curve=g[:,:,3:];families={}
        def add(k,mask,err):
            ind=np.flatnonzero(mask);families[k]=(ind,np.asarray(err)[ind]);return ind
        lowvis=valid&~self.board&~self.crop
        for s,foot in enumerate(('left','right')):
            for name,j,k in [('elbow',18+s,7+s),('wrist',20+s,9+s),('knee',4+s,13+s),('ankle',7+s,15+s)]:
                raw=self.raw[:,k];xy=raw[:,:2];mask=valid&(raw[:,2]>2.5)&np.isfinite(xy).all(1)&(xy>[3,3]).all(1)&(xy<[1917,1077]).all(1)
                if name in ('knee','ankle'):mask&=lowvis
                res=uv[:,j]-xy;add('pose_'+name+'_'+foot,mask,np.linalg.norm(res,axis=1));add('move_'+name+'_'+foot,visible_edges(mask,shots),np.r_[0.,np.linalg.norm(np.diff(res,axis=0),axis=1)])
            for name,(lines,w) in dict(self.line,corroborated=(self.machine_line,self.machine_ok.astype(float))).items():
                mask=lowvis&(w[:,s]>.5);ind=np.flatnonzero(mask);families['fragment_'+name+'_'+foot]=ind,segment_error(curve[ind,s],lines[ind,s])
            for name,(xy,w) in self.uvtrack.items():
                mask=lowvis&(w[:,s]>.5);err=boots[:,s]-xy[:,s];add('track_'+name+'_'+foot,mask,np.linalg.norm(err,axis=1));add('track_flow_'+name+'_'+foot,visible_edges(mask,shots),np.r_[0.,np.linalg.norm(np.diff(err,axis=0),axis=1)])
        needed={r['pts'] for r in self.rows}|{r['end_pts'] for r in self.rows if 'end_pts' in r};maps={}
        for stamp in needed:
            i=self.clock.index(stamp);j=uv[i];entry=dict(pelvis=j[1:3].mean(0),left_knee=j[4],right_knee=j[5],left_wrist=j[20],right_wrist=j[21],left_elbow=j[18],right_elbow=j[19]);maps[stamp]=entry
            for s,foot in enumerate(('left','right')):entry.update({foot+'_'+key:value for key,value in dict(rail=curve[i,s],steel=curve[i,s,1],boot_mean_uv=boots[i,s]).items()})
            for k,(grp,v) in enumerate(self.proxies.items()):entry[grp+'_head']=j[34+k];entry[grp+'_right_boot']=np.asarray(v['boot_weights'])@g[i,1,:3]
        values=defaultdict(list)
        for ri,row in enumerate(self.rows):
            if row['op']=='unordered' and ri in self.associations:
                result=[dict(key=key,error_px=float(np.linalg.norm(maps[row['pts']][key]-v))) for key,v in zip(self.associations[ri],row['source'])]
            else:
                result=measure(row,maps)
                if row['op']=='unordered':self.associations[ri]=[e['key'] for e in result]
            for x in result:
                name='manual_'+row['dataset']+'_'+('flow_' if row['op']=='flow' else '')+x['key'];values[name].append((self.clock.index(row['pts']),x['error_px']))
        for ri,row in enumerate(self.extra_pairs):
            ii=np.searchsorted(pts,row['ticks']);obs=np.array([mark['uv'] for mark in row['marks']]);k=('pair',ri)
            if k not in self.associations:
                opt=itertools.permutations(range(2),len(obs));self.associations[k]=min(opt,key=lambda s:np.linalg.norm(boots[ii].transpose(1,0,2)[list(s)]-obs,axis=2).sum())
            for j,s in enumerate(self.associations[k]):
                err=boots[ii,s]-obs[j];foot=('left','right')[s];values['dev_boot_'+foot].extend(zip(ii,np.linalg.norm(err,axis=1)));values['dev_boot_flow_'+foot].append((ii[1],np.linalg.norm(err[1]-err[0])))
        for k,rows in values.items():families[k]=tuple(map(np.array,zip(*rows)))
        if any(not np.isfinite(v).all() for _,v in families.values()):raise ValueError('Missing score for eligible source row')
        return families
