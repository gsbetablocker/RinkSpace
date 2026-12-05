"""Read-only checks of turn lobes, supported glides, airborne and exit shape.

The ice-plane curvature interval derives from original image readings on the
registered camera; the blade facing and reconstructed wrist/leg shape do not.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .action_clip_input import _sha256
from .programme_world_motion import ProgrammeMotion
from .programme_world_fit import calibration
from .programme_world_flight import registered_event
from .programme_motion_overlay import project_material
from .programme_world_review import segment_error


def lobe_geometry(t,xy,axis,peak):
    results=[]
    for ids in (np.flatnonzero(t<peak),np.flatnonzero(t>peak)):
        if len(ids)<4:results.append(None);continue
        tt=t[ids];x=xy[ids];u=(tt-tt.mean())/tt.std();_,v,half_a=np.polynomial.polynomial.polyfit(u,x,2)
        speed=np.linalg.norm(v);chord=x[-1]-x[0];den=np.linalg.norm(axis[ids],axis=1)*np.linalg.norm(chord)
        results.append(dict(curvature_m_inv=float(2*(v[0]*half_a[1]-v[1]*half_a[0])/speed**3) if speed>1e-7 else None,
            facing_cos=float(np.median((axis[ids]@chord)/den)) if den.min()>1e-8 else None))
    return results


def compare(base,candidate,reg,lobes,events,glides):
    read=lambda p:json.loads(p.read_text(encoding='utf8'));data=read(lobes);ev=read(events);gl=read(glides)
    rec,pts,_,cam=calibration(reg);ms=[ProgrammeMotion(base),ProgrammeMotion(candidate)]
    for file in (data,ev,gl):
        if file['source_sha256']!=rec['source']['sha256']:raise ValueError('Different action footage')
    if data['camera_sha256']!=rec['camera']['sha256']:raise ValueError('Different lobe camera')
    for m in ms:
        np.testing.assert_array_equal(pts,m.packet['pts']);np.testing.assert_array_equal(m.packet['time_base'],ev['time_base'])
        if str(m.packet['camera_sha256'])!=rec['camera']['sha256'] or str(m.packet['source_sha256'])!=ev['source_sha256']:raise ValueError('Different motion binding')
    turns=[];pieces=[];air=[];labels=('before','after');signs=[[],[]]
    for item in data['turns']:
        ix=np.searchsorted(pts,item['pts']);np.testing.assert_array_equal(pts[ix],item['pts']);s=('left','right').index(item['side']);row=dict(peak=item['peak'],side=item['side'],pts=item['pts'],source_interval=item['entry_exit']);obs=np.asarray(item['source_uv']);t=ms[0].times[ix]
        for im,(m,key) in enumerate(zip(ms,labels)):
            g=m(t)['skates'][:,s,3:];direction=g[:,2,:2]-g[:,0,:2];p=lobe_geometry(t,g[:,1,:2],direction,item['peak']);
            for estimate,reference in zip(p,item['entry_exit']):
                if reference is None or estimate is None or estimate['curvature_m_inv'] is None:continue
                low,_,hi=reference['signed_curvature_m_inv'];c=estimate['curvature_m_inv'];estimate['inside_conditional_interval']=bool(low<=c<=hi)
                if low*hi>0:signs[im].append(bool(c*low>0))
            uv=project_material(cam,m,ix,lambda st:st['skates'][:,s,3:])[:,:,:2];err=segment_error(uv,obs[:,None]);row[key]=dict(entry_exit=p,photographed_steel_to_line_px=err.tolist())
        turns.append(row)
    for item in gl['glides']:
        a,b=item['range'];t=ms[0].times[(ms[0].times>=a)&(ms[0].times<=b)];foot=item['foot'];row: dict=dict(source_s=[a,b],foot=foot,description=item['action'],native=len(t))
        if foot in ('left','right'):
            s=('left','right').index(foot)
            for m,key in zip(ms,labels):
                st,_,_,ds=m.velocities(t);g=st['skates'];d=g[:,s,5,:2]-g[:,s,3,:2];d/=np.linalg.norm(d,axis=1,keepdims=True).clip(1e-8)
                vel=ds[:,s,4,:2];slip=abs(d[:,0]*vel[:,1]-d[:,1]*vel[:,0]);height=g[:,s,3:,2].min(1);row[key]=dict(lateral_speed_p50_p95_m_s=np.percentile(slip,[50,95]).tolist(),stance_min_nodes_range_m=[float(height.min()),float(height.max())],free_blade_rise_range_m=np.ptp(g[:,1-s,4,2]).item())
        else:row['limitation']='No unique loaded foot; no side-specific glide score.'
        pieces.append(row)
    for item in ev['flights']:
        event=registered_event(ms[0],item);off,on=event.get('source_transition_s',[event['takeoff'][1],event['landing'][0]])
        row=dict(name=item['name'],takeoff_s=off,land_s=on,source_inferred_takeoff_side=item['takeoff_foot'],source_inferred_landing_side=item['landing_foot'],phases={})
        for phase,(lo,hi) in dict(entry=(off-.2,off),air=(off,on),exit=(on,on+.35)).items():
            t=np.linspace(lo,hi,int(np.ceil((hi-lo)/.005))+1);states=[m(t) for m in ms];sub={}
            for st,label in zip(states,labels):
                j=st['joints'];body=(st['rotations'][:,0,None].swapaxes(-2,-1)@(j-j[:,0,None])[...,None])[...,0];r=np.linalg.norm(body[:,[20,21]][:,:,[0,2]],axis=2);d=body[:,7]-body[:,8];sub[label]=dict(wrist_horizontal_radius_p50_m=np.median(r,axis=0).tolist(),ankle_separation_p50_m=float(np.median(np.linalg.norm(d,axis=1))),ankle_fore_aft_range_m=[float(d[:,2].min()),float(d[:,2].max())]);
            relatives=[(st['rotations'][:,0].swapaxes(1,2)@(st['joints'][:,7]-st['joints'][:,8])[:,:,None])[:,:,0] for st in states];x,y=relatives
            sub['separated_ankle_order_reversals']=int(((x*y<0)&(abs(x)>.04)&(abs(y)>.04))[:,[0,2]].any(1).sum());sub['max_joint_shift_m']=float(np.linalg.norm(states[0]['joints']-states[1]['joints'],axis=2).max());sub['samples']=len(t);row['phases'][phase]=sub
        air.append(row)
    return dict(base_sha256=_sha256(base),candidate_sha256=_sha256(candidate),lobes_sha256=_sha256(lobes),events_sha256=_sha256(events),glides_sha256=_sha256(glides),turns=turns,glides=pieces,jump_phases=air,same_curvature_sign_as_unambiguous_source_interval=[dict(matches=sum(seq),compared=len(seq)) for seq in signs],meaning='The model uses the same middle material through each observed lobe, not a measured contact centre. Projected line distance is not an observed named blade endpoint. Facing in the historical registration used its older blade model, and is not independent ground truth. Source-missing exit phases are not filled.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('base','candidate','reg','lobes','events','glides','out'):p.add_argument(k,type=Path)
    args=p.parse_args();kw=vars(args).copy();out=kw.pop('out');result=compare(**kw)
    with out.open('x',encoding='utf8') as f:json.dump(result,f,indent=2,allow_nan=False,ensure_ascii=False)
