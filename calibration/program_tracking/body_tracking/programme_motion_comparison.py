"""Compare the same source exposures with world travel and original-image motion."""
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import pdist

from .action_clip_input import _sha256
from .programme_world_review import distribution


def travel(xy):
    return dict(diameter_m=float(pdist(xy).max()), endpoint_m=float(np.linalg.norm(xy[-1]-xy[0])),
                length_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()))


def compare(path,evidence_path,marks_path,events_path=None,*,registration=None):
    folder=path.with_suffix('')
    reads=json.loads(marks_path.read_text(encoding='utf8'))
    with np.load(evidence_path/'source_motion.npz') as flow:
        pts=flow['pts']; joint_ids=flow['joint_ids']
        if str(flow['source_sha256'])!=reads['source_sha256']:raise ValueError('Different source film')
        steps=[(lag,flow[displacement],flow[weight]) for lag,displacement,weight in
               [(1,'motion','weight'),(4,'lag4','weight4')]]
    with np.load(folder/'errors.npz') as z:
        np.testing.assert_array_equal(z['pts'],pts)
        root=z['joints'][:,0];skate=z['gear'][:,:,4]
    body=[];feet=[];source_pts=[]
    for file in sorted(folder.glob('s??.npz')):
        with np.load(file) as z:
            source_pts.extend(z['pts']);body.append(z['joint55_uv'][:,joint_ids]);feet.append(z['skate6_uv'])
    np.testing.assert_array_equal(pts,source_pts)
    feet=np.concatenate(feet)
    nodes=np.concatenate((np.concatenate(body),feet.reshape(len(pts),12,2)),axis=1)
    t=pts*reads['time_base'][0]/reads['time_base'][1]
    result=dict(parameter_sha256=_sha256(path),source_sha256=reads['source_sha256'],
                observed_motion=str(evidence_path/'source_motion.npz'),manually_measured=str(marks_path))
    result['opening_pelvis']=travel(root[:len(body[0]),:2])
    result['spins']=[]
    if registration is not None:
        from .programme_world_fit import calibration
        doc,clock,_,camera=calibration(registration)
        np.testing.assert_array_equal(clock,pts)
        if doc['source']['sha256']!=reads['source_sha256']:raise ValueError('Different camera source')
        scale=camera.info['metres_per_scene_unit']
    for event in reads['spins']:
        a,b=event['range']; use=(t>=a)&(t<=b)
        right=np.interp(t[use],event['support_times'],event['right_weight'])[:,None]
        track=(1-right)*skate[use,0,:2]+right*skate[use,1,:2]
        result['spins'].append(dict(source_s=[a,b],support_motion=travel(track),
                                    centre_motion=travel(gaussian_filter1d(track,10,axis=0,mode='nearest'))))
        if registration is not None:
            rows=[r for r in reads['rows'] if r['side'] in ('left','right') and
                  a<=r['pts']*reads['time_base'][0]/reads['time_base'][1]<=b]
            if len(rows)<2:continue
            stamps=[r['pts'] for r in rows];index=np.searchsorted(pts,stamps)
            np.testing.assert_array_equal(pts[index],stamps)
            uv=np.array([r['uv'] for r in rows]);side=np.array([int(r['side']=='right') for r in rows])
            world=skate[index,side];spans=[]
            # These three planes measure the sensitivity of apparent travel to
            # the ice datum. They do not impose contact on the motion function.
            for height in (-.03,0.,.03):
                xyz=world.copy();xyz[:,2]=height
                for _ in range(6):
                    pixel,J=camera.with_jacobian(xyz[:,None]/scale,index)
                    xyz[:,:2]+=np.linalg.solve(J[:,0,:,:2]/scale,(uv-pixel[:,0])[:,:,None]).squeeze(-1)
                spans.append(dict(plane_height_m=height,diameter_m=travel(xyz[:,:2])['diameter_m']))
            result['spins'][-1]['native_read_travel']=dict(samples=len(index),pts=stamps,
                model_diameter_at_same_pts_m=travel(world[:,:2])['diameter_m'],projected_ice_planes=spans)
    checks=[]
    for row in reads['rows']:
        if row['role']!='check':continue
        i=int(np.searchsorted(pts,row['pts']))
        if pts[i]!=row['pts']:raise ValueError('No matching PTS')
        centre=feet[i,:,4]
        pred=centre.mean(0) if row['side']=='both' else centre[int(row['side']=='right')]
        checks.append(dict(pts=row['pts'],side=row['side'],px=float(np.linalg.norm(pred-row['uv']))))
    result['heldout_pivot_px']=distribution([r['px'] for r in checks]);result['pivot_checks']=checks
    velocity={}
    count=len(joint_ids)
    groups={'body':np.arange(count),'left_steel':np.arange(count+3,count+6),
            'right_steel':np.arange(count+9,count+12)}
    for span,step,w in steps:
        r=np.linalg.norm(nodes[span:]-nodes[:-span]-step[span:],axis=-1)
        reliable=(w[span:]>=.55)&(np.arange(span,len(pts))[:,None]%7==0)
        for name,idx in groups.items():
            for label,mask in [('tracked',reliable),('stable_in_image',reliable&(np.linalg.norm(step[span:],axis=-1)<1.5*span))]:
                good=r[:,idx][mask[:,idx]]
                velocity[f'{span}_{name}_{label}']=dict(**distribution(good),above_6px=int((good>6).sum()))
    result['image_motion_px']=velocity
    result['image_motion_definition']='Native material links at every seventh arrival. Four-exposure links are withheld. One-exposure links also enter the material fit.'
    check=evidence_path/'native_pair_check.npz'
    named=evidence_path/'named_pair_check.npz'
    if named.is_file():check=named
    if check.exists():
        with np.load(check) as src:
            np.testing.assert_array_equal(src['pts'],pts)
            if str(src['source_sha256'])!=reads['source_sha256']:raise ValueError('Different source')
            step=src['motion'][2:];quality=src['weight'][2:]
        pair=np.concatenate((np.concatenate(body)[:,[list(joint_ids).index(k) for k in (4,5,18,19,20,21,7,8)]],
                             feet[:,0,1:3],feet[:,1,1:3]),1)
        residual=np.linalg.norm(pair[2:]-pair[:-2]-step,axis=2)
        result['independent_two_exposures_px']={}
        result['independent_two_exposures_source']=str(check)
        for name,group in [('body',slice(0,8)),('left_shoe',slice(8,10)),('right_shoe',slice(10,12))]:
            for label,filter0 in [('all',quality>=.55),('stable_in_image',(quality>=.55)&(np.linalg.norm(step,axis=2)<3.))]:
                sample=residual[:,group][filter0[:,group]]
                result['independent_two_exposures_px'][name+'_'+label]=dict(**distribution(sample),above_6px=int((sample>6).sum()))
        by_shot=[]
        begin=0
        for shot,uv in enumerate(body,1):
            end=begin+len(uv);rows=(np.arange(2,len(pts))>=begin+2)&(np.arange(2,len(pts))<end)
            detail=dict(shot=f's{shot:02}',source_s=[float(t[begin]),float(t[end-1])])
            for side,group in [('left',slice(8,10)),('right',slice(10,12))]:
                eligible=rows[:,None]&(quality[:,group]>=.55)&(np.linalg.norm(step[:,group],axis=2)<3.)
                values=residual[:,group][eligible]
                detail[side]=dict(n=len(values),above_6px=int((values>6).sum()))
                if len(values):
                    peak=np.argmax(np.where(eligible,residual[:,group],-1))//2+2
                    detail[side].update(p90_px=float(np.percentile(values,90)),max_px=float(values.max()),peak_pts=int(pts[peak]))
            by_shot.append(detail);begin=end
        result['stable_shoe_pairs_by_shot']=by_shot
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:phase=z['phase']
    with np.load(folder/'errors.npz') as z:direction=z['gear'][:,:,5]-z['gear'][:,:,3]
    with np.load(folder/'errors.npz') as z:
        material=z['gear'][:,:,3:];joints=z['joints'];jitter_t=t[2:-1]
    if events_path is not None:
        ev=json.loads(events_path.read_text(encoding='utf8'));quiet=np.ones(len(jitter_t),bool)
        for interval in ev.get('lower_body_crop',[]):
            if 'standing_until' in interval:
                begin=interval['range'][0];end=interval['standing_until'];rows=(t>=begin)&(t<=end)
                result['opening_standing_pelvis']=dict(source_s=[begin,end],**travel(root[rows,:2]))
                result['opening_standing_blades']=dict(source_s=[begin,end],observability='推断；双刀位于原片下缘之外',
                    **{side:dict(**travel(skate[rows,k,:2]),midpoint_z_m=distribution(skate[rows,k,2]))
                       for k,side in enumerate(['left','right'])})
                break
        for e in ev['rotations']:
            a,b=e['range'];quiet&=(jitter_t<a-.25)|(jitter_t>b+.25)
        result['outside_rotation_third_difference_cm']={
            'steel':distribution(100*np.linalg.norm(np.diff(material,n=3,axis=0),axis=3)[quiet]),
            'body':distribution(100*np.linalg.norm(np.diff(joints[:,[4,5,7,8,16,17,18,19,20,21]],n=3,axis=0),axis=2)[quiet])}
        from .programme_world_motion import quat_matrices
        with np.load(path) as packet:frame=quat_matrices(packet['local_quaternion'][:,0]).transpose(0,2,1)
        root_relative=np.einsum('nij,nkj->nki',frame,
              np.concatenate((material.reshape(len(t),6,3),joints[:,[4,5,7,8,16,17,18,19,20,21]]),1)-root[:,None])
        result['rotating_frame_third_difference_cm']=[]
        for event in ev['rotations']:
            a,b=event['range'];rows=(t>=a)&(t<=b)
            if rows.sum()<4:continue
            change=100*np.linalg.norm(np.diff(root_relative[rows],n=3,axis=0),axis=2)
            result['rotating_frame_third_difference_cm'].append(dict(name=event.get('name'),source_s=[a,b],
                steel=distribution(change[:,:6]),body=distribution(change[:,6:])))
    result['support_rotations']=[]
    for event in reads['spins']:
        for a,b,left,right in zip(event['support_times'],event['support_times'][1:],event['right_weight'],event['right_weight'][1:]):
            if left!=right:continue
            s=int(left);sel=(t>=a)&(t<=b)&np.isfinite(phase);sel=np.flatnonzero(sel)
            d=direction[sel,s];angle=np.unwrap(np.arctan2(d[:,1],d[:,0]));observed=np.unwrap(phase[sel])
            result['support_rotations'].append(dict(side=s,range=[a,b],model_turns=float((angle[-1]-angle[0])/(2*np.pi)),
                reference_turns=float((observed[-1]-observed[0])/(2*np.pi)),opposite_steps=int((np.diff(angle)*np.sign(np.median(np.diff(observed)))<-.04).sum()),
                end_height_difference_m=distribution(np.abs(d[:,2]))))
    (folder/'source_motion_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    return result
