"""Read back the continuous model, native skates, source pixels and all annotated turns."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from articulation_refit import OUT, PARENT, UPPER
from body_rotation_refit import degrees
from joint_validation import JUMPS
from query_single_motion import ProgrammeMotion
from review_body_rotation import pose_stats
from runner_image_review import digest, write


def quantiles(values):
    x=np.asarray(values)
    x=x[np.isfinite(x)]
    return dict(count=len(x),p50_p95_p99_max=np.percentile(x,[50,95,99,100]).tolist()) if len(x) else dict(count=0)


def motion_series(z, earlier):
    local=z['local_R_mid']
    delta=local[:-1].swapaxes(-1,-2)@local[1:]
    rv=np.rad2deg(Rotation.from_matrix(delta.reshape(-1,3,3)).as_rotvec().reshape(*delta.shape[:-2],3))
    speed=np.linalg.norm(rv,axis=-1)
    acceleration=np.linalg.norm(rv[1:]-rv[:-1],axis=-1)
    reversal=((rv[1:]*rv[:-1]).sum(-1)<0)&(np.minimum(speed[1:],speed[:-1])>10)
    joints=z['native22_world_mid']
    def axis(j,r):
        return (r.swapaxes(-1,-2)@(j[:,16]-j[:,17])[...,None])[...,0]
    chest=axis(joints,z['Q_world_mid'])
    return acceleration,reversal,degrees(chest,earlier)[1:-1]


def core():
    key=digest(OUT/'candidate.npz')
    model=ProgrammeMotion(OUT)
    pts=model.pts
    clock=pts/12800.
    shot=model.camera.shot_ids
    shots=(shot[:-2]==shot[1:-1])&(shot[2:]==shot[1:-1])
    timeline=json.loads((Path(__file__).resolve().parents[2]/'action_timeline_1119.json').read_text('utf8'))
    def inside(first,last):return (pts>=first)&(pts<=last)
    jumps=np.logical_or.reduce([(clock>=a-.3)&(clock<=b+.3) for _,a,b in JUMPS])
    scopes={'whole':np.ones(len(clock),bool),'nonjump':~jumps}
    motion_continuous=np.isclose(np.diff(clock),.02)
    continuous_triples=motion_continuous[:-1]&motion_continuous[1:]
    cuts=np.r_[False,(~shots)&continuous_triples,False]
    scopes['camera_changes']=cuts
    scopes.update({row['official_code']:inside(row['first_pts'],row['last_pts']) for row in timeline['elements']})
    turns=[]
    for row in timeline['turn_reviews']:
        mask=inside(row['first_pts'],row['last_pts'])
        turns.append(mask)
        title=f"{row['first_pts']/12800:.2f} {row['label']}"
        scopes[title]=mask
    scopes['marked_turns']=np.logical_or.reduce(turns)
    scopes['remaining_glides']=~jumps&~np.logical_or.reduce([scopes[x] for x in ('FCSp4','StSq4','LSp4','CCoSp4')])
    with np.load(PARENT.parent/'single_motion/result.npz') as z:
        j=z['native22_world_mid']
        earlier=(z['Q_world_mid'].swapaxes(-1,-2)@(j[:,16]-j[:,17])[...,None])[...,0]
    from scipy.interpolate import CubicSpline
    norms={}
    with np.load(OUT/'trajectory.npz') as packet:
        times=packet['csk_seconds']
        for field in ('csk_pose_quat','csk_leg_frame_quat'):
            qq=packet[field].reshape(len(times),-1,4)
            rate=CubicSpline(times,qq,bc_type='natural')(times,1)
            dt=np.diff(times)[:,None,None]/3.
            hull=np.stack((qq[:-1],qq[:-1]+dt*rate[:-1],qq[1:]-dt*rate[1:],qq[1:]),axis=1)
            mid=qq[:-1]+qq[1:];mid/=np.maximum(np.linalg.norm(mid,axis=-1,keepdims=True),1.e-14)
            norms[field]=float((hull*mid[:,None]).sum(-1).min())
            if norms[field]<=.01:raise ValueError(('Unstable interpolated quaternion',field,norms[field]))
    groups={'upper':UPPER-1,'legs':np.array([1,2,4,5,7,8])-1}
    comparison={}
    examples={}
    jump={}
    for label,folder in [('previous',PARENT),('current',OUT)]:
        with np.load(folder/'result.npz') as z:
            assert str(z['transfer_parameter_sha256'])==digest(folder/'candidate.npz')
            np.testing.assert_array_equal(z['source_pts'],pts)
            d,rev,chest=motion_series(z,earlier)
            frames=z['native_body_FK_world_R_mid']
            thorax=frames[:,0].swapaxes(-1,-2)@frames[:,9]
            angle=np.abs(np.rad2deg(np.arctan2(thorax[:,0,2]-thorax[:,2,0],thorax[:,0,0]+thorax[:,2,2])))
            for case,whole in scopes.items():
                valid=(continuous_triples if case in ('whole','camera_changes') else shots)&whole[1:-1]
                row={}
                for part,g in groups.items():
                    row[part]=dict(step_change_degrees=quantiles(d[valid][:,g]),
                        immediate_reversals=int(rev[valid][:,g].sum()))
                row['pelvis_relative_shoulder_axis_vs_earlier_deg']=quantiles(chest[valid])
                row['thorax_twist_about_pelvis_longitudinal_axis_deg']=quantiles(angle[1:-1][valid])
                comparison.setdefault(case,{})[label]=row
            for sec,joint in [(72.26,18),(99.04,21),(148.04,20),(152.48,7),(118.24,4),(178.12,5)]:
                i=abs(clock[1:-1]-sec).argmin()
                examples.setdefault(str(sec),{})[label]=dict(joint=joint,step_change_deg=float(d[i,joint-1]))
            for name,a,b in JUMPS:
                jump.setdefault(name,{})[label]=pose_stats(z['native22_world_mid'],z['local_R_mid'],(clock>=a)&(clock<=b))
    # The compact interpolant and the full SMPL-X chain both evaluate at
    # arbitrary times. Include off-centre queries in every exposure interval.
    from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
    cams=[BladeTrajectory(folder/'trajectory.npz') for folder in (PARENT,OUT)]
    times=np.sort(np.r_[clock,np.concatenate([clock[:-1]+d*np.diff(clock) for d in (.25,.5,.75)])])
    bounds={}
    for tt in np.array_split(times,150):
        a,b=[c(tt) for c in cams]
        for field in ('origin_m','boot_rotation','running_edges_m','rear_m','toe_pick_m'):
            err=float(np.max(abs(a[field]-b[field])))
            bounds[field]=max(bounds.get(field,0.),err)
    if max(bounds.values())>1.e-7:raise ValueError(('Changed skate trajectory',bounds))
    jumps={name:{side:{k:v for k,v in r.items()} for side,r in sides.items()} for name,sides in jump.items()}
    result=dict(candidate_sha256=key,parent_sha256=digest(PARENT/'candidate.npz'),frames=len(clock),
        source_seconds=clock[[0,-1]].tolist(),source_timeline_sha256=digest(Path(__file__).resolve().parents[2]/'action_timeline_1119.json'),
        intervals=comparison,examples=examples,jumps=jumps,gear_probe_times=len(times),gear_max_absolute_change=bounds,quaternion_norm_lower_bounds=norms,
        metrics='Local rotation increment change over two consecutive 20 ms intervals. Reversals require >10 degrees on both steps and a negative dot product. Whole and camera_changes include camera transitions. Action subsets use only within-shot triples.')
    write(OUT/'articulation_motion.json',result)
    print('nonjump',comparison['nonjump'],'skates',bounds,flush=True)


def finish():
    proof=json.loads((OUT/'articulation_motion.json').read_text('utf8'))
    key=digest(OUT/'candidate.npz')
    assert proof['candidate_sha256']==key
    with np.load(OUT/'pixel_errors.npz') as new,np.load(PARENT/'pixel_errors.npz') as old:
        assert str(new['model_sha256'])==key
        np.testing.assert_array_equal(new['pts'],old['pts'])
        pixel={}
        for field in ('boot','steel','body_iou'):
            a,b=old[field],new[field]
            mask=np.isfinite(a)&np.isfinite(b)
            diff=(b-a)[mask]
            pixel[field]=dict(previous=quantiles(a[mask]),current=quantiles(b[mask]),common=int(mask.sum()),
                changed_over_one_pixel=int((np.abs(diff)>1).sum()) if field!='body_iou' else None,
                gained_observations=int((~np.isfinite(a)&np.isfinite(b)).sum()),
                lost_observations=int((np.isfinite(a)&~np.isfinite(b)).sum()))
            if field!='body_iou':
                pixel[field]['missed_previous_current']=[int(x['missed_'+field].sum()) for x in (old,new)]
                pixel[field]['largest_worsening_px']=float(max(np.max(diff),0))
                foot={}
                for f,label in enumerate(('left','right')):
                    ok=mask[:,f]
                    change=b[:,f]-a[:,f]
                    peak=np.nanargmax(change)
                    foot[label]=dict(previous=quantiles(a[ok,f]),current=quantiles(b[ok,f]),
                        exact_matches=int((change[ok]==0).sum()),worse_by_over_one_px=int((change[ok]>1).sum()),
                        worst_increase_px=float(change[peak]),worst_source_seconds=float(new['pts'][peak]/12800.))
                pixel[field]['feet']=foot
    source=json.loads((OUT/'programme_review.json').read_text('utf8'))
    assert source['candidate_sha256']==key
    proof.update(raster=pixel,source_body_pixels=source['source_body_pixels'])
    proof['source_wrist_readings']=source['wrist_checks']
    write(OUT/'articulation_review.json',proof)
    print(json.dumps(pixel),flush=True)


def player_check():
    from rinkspace.viewer3d.data import ResultCatalog
    model=ProgrammeMotion(OUT)
    sample=np.array([29.14,44.98,48.44,49.80,72.26,77.96,85.14,99.04,117.54,138.92,148.04,152.48,161.08,175.24,178.12])
    rows=np.searchsorted(model.pts,np.rint(sample*12800).astype(int))
    surface=model.ref.binding.surface
    owner=np.argmax(surface.weights,axis=1)
    chunks={}
    # Equal coverage of each limb rather than oversampling the head topology.
    for label,groups in dict(trunk=[0,3,6,9,12,13,14,15],arms=[16,17,18,19,20,21],legs=[1,2,4,5,7,8]).items():
        chunks[label]=np.concatenate([v[np.linspace(0,len(v)-1,min(24,len(v)),dtype=int)]
            for g in groups if len(v:=np.flatnonzero(owner==g))])
    ids=np.concatenate(list(chunks.values()))
    stamp=model.pts/12800.
    shots=model.camera.shot_ids
    report={}
    for label,folder in [('previous',PARENT),('current',OUT)]:
        cat=ResultCatalog(config=folder/'viewer3d.json')
        cache,_=cat.cache_path(cat.config['default_variant'])
        meta=json.loads((cache/'metadata.json').read_text('utf8'))
        assert Path(meta['source_result']).resolve()==(folder/'result.npz').resolve()
        assert meta['variant']['parameter_sha256']==digest(folder/'candidate.npz')
        assert meta['variant']['result_sha256']==digest(folder/'result.npz')
        verts=np.load(cache/'vertices.npy',mmap_mode='r')
        assert len(verts)==len(model.pts)==meta['frames']
        with np.load(folder/'result.npz') as z:
            root=z['Q_world_mid'];pelvis=z['native22_world_mid'][:,0]
        # Measure the motion of points on the actual player surface in the
        # pelvis frame. The player's camera and whole-body spin cancel out.
        xyz=np.concatenate([np.einsum('nji,nkj->nki',root[a:a+128],
            verts[a:a+128,ids]-pelvis[a:a+128,None]) for a in range(0,len(verts),128)])
        delta=np.linalg.norm(np.diff(xyz,n=2,axis=0),axis=-1)
        offset=0;measure={}
        for part,v in chunks.items():
            line=np.percentile(delta[:,offset:offset+len(v)],90,axis=1)
            valid=(shots[1:-1]==shots[:-2])&(shots[1:-1]==shots[2:])
            measure[part]=quantiles(line[valid])
            offset+=len(v)
        report[label]=measure
        if label=='current':
            native=model(stamp[rows],surface=True)['body_vertices_m']
            err=float(np.abs(native-verts[rows]).max())
            np.testing.assert_allclose(native,verts[rows],rtol=0,atol=3.e-5)
    write(OUT/'player_mesh_check.json',dict(model=digest(OUT/'candidate.npz'),result=meta['variant']['result_sha256'],
        cache=str(cache),frames=len(verts),vertices_per_frame=verts.shape[1],sample_seconds=stamp[rows].tolist(),
        max_sampled_vertex_difference_m=err,mesh_motion=report,mesh_samples=len(ids),
        mesh_measure='Per-exposure P90 of actual pelvis-relative vertex second differences, model metres per two 20 ms steps; within camera shots.'))
    print('Native player surface',len(verts),verts.shape[1],err,report,flush=True)


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--finish',action='store_true')
    cli.add_argument('--model',type=Path,default=OUT)
    cli.add_argument('--player-mesh',action='store_true')
    args=cli.parse_args()
    OUT=args.model
    if args.player_mesh:player_check()
    elif args.finish:finish()
    else:core()

