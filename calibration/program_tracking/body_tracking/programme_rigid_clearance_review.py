"""Compare actual full-programme hardware at native and fractional exposure times.

No viewer bake, parameter edits or ground-contact inference. Camera, original time
base and evidence identity must match. Counts use the union of affected feet.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .action_clip_input import _sha256
from .programme_motion_overlay import project_material
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion
from .programme_world_player import equipment


def paired_levels(old,new,times):
    r={}
    for name,z in [('before',old),('after',new)]:
        if z.shape!=(len(times),2) or not np.isfinite(z).all():raise ValueError('Missing or invalid hardware position')
        r[name]={s:dict(min_m=float(col.min()),worst_source_s=float(times[col.argmin()])) for s,col in zip(('left','right'),z.T)}
    for band in (.005,.020):
        a,b=old<-band,new<-band
        def pairs(x,y):return dict(before=int(x.sum()),after=int(y.sum()),new=int((~x&y).sum()),resolved=int((x&~y).sum()))
        r[f'{band*1000:.0f}mm']={s:pairs(a[:,i],b[:,i]) for i,s in enumerate(('left','right'))}
        r[f'{band*1000:.0f}mm']['any']=pairs(a.any(1),b.any(1))
    return r


def sample(model,t):
    p=model.packet
    if 'skate_mesh_local_m' in p:
        cloud=p['skate_mesh_local_m'];f=p['skate_mesh_faces'];steel=np.isin(p['skate_mesh_parts'],['steel_runner','toe_pick_head'])
        if not steel.any() or steel.all():raise ValueError('No identified steel and hard shoe')
        ids=[np.unique(f[steel]),np.unique(f[~steel])]
    else:
        cloud=equipment(p);ids=[slice(14,None),slice(None,14)]
    z=[];c=[];body=[];steel_mid=[];nodes=[]
    for a in range(0,len(t),96):
        state=model(t[a:a+96]);j=state['joints'];rot=state['rotations'][:,[7,8],2,:]
        heights=j[:,[7,8],2,None]+np.einsum('nsj,svj->nsv',rot,cloud)
        z.append(np.stack([heights[:,:,k].min(2) for k in ids],axis=1));body.append(j);c.append(state['com'])
        steel_mid.append(state['skates'][:,:,4]);nodes.append(state['skates'][:,:,:,2])
    return {k:np.concatenate(v) for k,v in dict(z=z,joints=body,com=c,mid=steel_mid,node_z=nodes).items()}


def source_pairs(doc,camera,old,new):
    if str(old.packet['source_sha256'])!=doc['source_sha256']:raise ValueError('Additional source readings mismatch')
    np.testing.assert_array_equal(doc['time_base'],old.packet['time_base']);out=[];rows=doc['pairs']
    ticks=np.array([i for row in rows for i in row['ticks']]);indices=np.searchsorted(old.packet['pts'],ticks)
    np.testing.assert_array_equal(old.packet['pts'][indices],ticks)
    np.testing.assert_array_equal(camera.shot_ids[indices],np.repeat([r['shot'] for r in rows],2))
    centres=lambda st:st['skates'][:,:,:3].mean(2)
    xy=[project_material(camera,model,indices,centres)[:,:,:2].reshape(-1,2,2,2) for model in (old,new)]
    for j,row in enumerate(rows):
        obs=np.array([mark['uv'] for mark in row['marks']]);n=len(obs);sampled=[]
        if n:
            # One unordered association from the parent and both exposures; lock it for the trial.
            options=list(itertools.permutations([0,1],n));uv=xy[0][j].transpose(1,0,2)
            chosen=min(options,key=lambda sides:np.linalg.norm(uv[list(sides)]-obs,axis=-1).sum())
            for i,s in enumerate(chosen):
                entry={'parent_matched_side':int(s),'radius_px':row['marks'][i]['approx_source_read_radius_px']}
                for key,proj in zip(('before','after'),xy):
                    d=proj[j,:,s]-obs[i];entry[key]=dict(position_px=np.linalg.norm(d,axis=1).tolist(),displacement_px=float(np.linalg.norm(d[1]-d[0])))
                sampled.append(entry)
        out.append(dict(shot=row['shot'],pts=row['ticks'],unscored=row['unscored'],materials=sampled))
    return out


def validate_motion_parent(a,b,digest):
    if 'quality_baseline_sha256' not in b:
        if str(b.get('boot_ground_parent_sha256',''))!=digest:raise ValueError('Trial is not based on this parent')
        if not np.array_equal(a['pelvis_world_m'],b['pelvis_world_m']):raise ValueError('Frozen pelvis changed')
        return
    if str(b['quality_baseline_sha256'])!=digest or str(b.get('quality_mass_policy',''))!='reference_z_on_source_supports':
        raise ValueError('Unexpected whole-body proposal or mass policy')
    for k in ('pelvis_world_m','pelvis_velocity_offset_m_s','pelvis_midpoint_offset_m','pelvis_quarter_offset_m'):
        if k in a or k in b:
            if k not in b or not np.array_equal(a.get(k,np.zeros_like(b[k]))[...,:2],b[k][...,:2]):raise ValueError('Frozen horizontal root changed: '+k)


def run(reg,base,candidate,focus,output,observations=None):
    import csv
    rec,pts,_,cam=calibration(reg);a,b=ProgrammeMotion(base),ProgrammeMotion(candidate)
    for m in (a,b):
        p=m.packet;np.testing.assert_array_equal(p['pts'],pts)
        if any(str(p[k+'_sha256'])!=rec[k]['sha256'] for k in ('source','camera')):raise ValueError('Different film/camera')
    np.testing.assert_array_equal(a.packet['time_base'],b.packet['time_base'])
    validate_motion_parent(a.packet,b.packet,_sha256(base))
    # Subdivide each real PTS interval, not nominal fps. A fractional sample at the
    # view change is attributed to the earlier exposure for per-shot counting.
    t=np.r_[np.column_stack([a.times[:-1]+v*np.diff(a.times) for v in (0.,.25,.5,.75)]).ravel(),a.times[-1]]
    old,new=sample(a,t),sample(b,t);k=np.arange(len(t));native=k%4==0;ss=cam.shot_ids[k//4];focusmask=(t>=focus[0]-1e-10)&(t<=focus[1]+1e-10)
    masks=dict(programme=np.ones(len(t),bool),focus=focusmask,outside=~focusmask)
    shots=list(dict.fromkeys(cam.shot_ids.tolist()));masks.update({s:ss==s for s in shots})
    zpaths={};flat=[]
    for name,mask in masks.items():
        zpaths[name]={}
        for clock,rows in [('native',mask&native),('quarter_grid_including_native',mask)]:
            secs=t[rows];report={};zpaths[name][clock]=report;report['samples']=int(rows.sum())
            for z,part in enumerate(('steel','shell')):
                metric=paired_levels(old['z'][rows,z],new['z'][rows,z],secs);report[part]=metric
                flat.append(dict(scope=name,clock=clock,part=part,samples=len(secs),**metric['20mm']['any'],
                    min_before_m=min(f['min_m'] for f in metric['before'].values()),min_after_m=min(f['min_m'] for f in metric['after'].values())))
            for key in ('com','joints','mid'):
                d=np.linalg.norm(new[key][rows]-old[key][rows],axis=-1);peak=d.reshape(len(secs),-1).max(1)
                report[key+'_change_m']=dict(max=float(peak.max()),p90=float(np.percentile(peak,90)),worst_source_s=float(secs[peak.argmax()]))
    cut=np.flatnonzero(cam.shot_ids[1:]!=cam.shot_ids[:-1])+1;cuts=[]
    for ci in cut:
        if ci<2 or ci+1>=len(pts):continue
        idx=4*np.arange(ci-2,ci+2);entry: dict=dict(source_s=float(a.times[ci]),shot=str(cam.shot_ids[ci]))
        for key,val in [('before',old),('after',new)]:
            d=np.diff(val['mid'][idx,:,:2],axis=0);entry[key]=dict(steel_middle_horizontal_steps_m=np.linalg.norm(d,axis=2).T.tolist(),
                    horizontal_vectors_m=d.transpose(1,0,2).tolist(),com_horizontal_steps_m=np.linalg.norm(np.diff(val['com'][idx,:2],axis=0),axis=1).tolist())
        cuts.append(entry)
    ret=dict(source_sha256=rec['source']['sha256'],camera_sha256=rec['camera']['sha256'],base=str(base),candidate=str(candidate),
             base_sha256=_sha256(base),candidate_sha256=_sha256(candidate),source_time_base=a.packet['time_base'].tolist(),
             focus_seconds=focus,first_last_pts=pts[[0,-1]].tolist(),shots=len(shots),all_scopes=zpaths,cuts=cuts,
             grid_note='Sub-exposure samples include both interval endpoints once over the whole sequence. Not new film or measured contact.')
    if observations:
        ret['new_source_read_sha256']=_sha256(observations);ret['new_source_pairs']=source_pairs(json.loads(observations.read_text(encoding='utf8')),cam,a,b)
    assert sum(zpaths[s]['native']['samples'] for s in shots)==len(pts)
    with output.with_suffix('.csv').open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    with output.open('x',encoding='utf8') as f:json.dump(ret,f,indent=2,ensure_ascii=False,allow_nan=False)
    return ret


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('reg','base','candidate','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--focus',type=float,nargs=2,required=True);p.add_argument('--observations',type=Path)
    args=p.parse_args();run(**vars(args))
