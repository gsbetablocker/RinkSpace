"""Select the deliverable on exact posed surfaces and native exposure rasters."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from whole_pose_audit import BASE,OUT,SurfaceAudit,log
from whole_pose_source import baseline,initialize,scores,taper
from whole_pose_repair import save
from query_single_motion import ProgrammeMotion
from runner_image_review import read_json,write,digest


def finish():
    with np.load(OUT/'balanced_controls.npz') as z:u=z['controls'];bones=z['bones']
    base=baseline();actual=np.load(OUT/'balanced_source.npz')['actual']
    m=ProgrammeMotion(BASE);t=m.pts/12800
    with np.load(OUT/'baseline_scan.npz') as z:old=z['counts'];pairs=z['pairs'];names=z['names']
    cache=Path(read_json(BASE/'player_mesh_check.json')['cache'])
    with np.load(cache/'state.npz') as z:
        surface=SurfaceAudit(m,{k:z[k][:1] if k in ('skate_lower','skate_upper') else z[k]
                    for k in ('skate_lower','skate_upper','skate_lower_faces','skate_upper_faces')})
    # Use exactly the same source geometry and anatomical exclusions as the
    # parent audit. Rows unaltered at their exposure centres retain that audit.
    counts=old.copy();changed=(u!=0).any(1);iteration=0;last=u.copy()
    with ProcessPoolExecutor(max_workers=5,initializer=initialize) as pool:
        while True:
            m.ref.continuous_skate_mount.set_anatomy(u,bones)
            rows=np.flatnonzero(changed)
            for a in range(0,len(rows),16):
                ix=rows[a:a+16];q=m(t[ix],surface=True)
                v=np.concatenate([q['body_vertices_m'],q['shoe_lower_m'][:,0],q['shoe_upper_m'][:,0],
                                  q['shoe_lower_m'][:,1],q['shoe_upper_m'][:,1]],axis=1)
                counts[ix]=surface.scan(v)[0]
                if a%1600==0:log('final mesh',iteration=iteration,frames=a+len(ix),of=len(rows))
            if iteration:
                ix=np.flatnonzero(np.convolve(changed.astype(int),np.ones(7,int),'same')>0)
                file=OUT/f'certify_{iteration}.npz';np.savez_compressed(file,controls=u,bones=bones)
                actual[ix]=scores(pool,file,ix,base)[ix]
            newly=(old.sum(1)==0)&counts.any(1)
            gear=((np.nan_to_num(actual[:,:4]-base[:,:4])>1e-7)|(actual[:,4:8]>base[:,4:8])|
                  (np.isfinite(base[:,:4])&~np.isfinite(actual[:,:4]))).any(1)
            drop=np.nan_to_num(actual[:,-1]-base[:,-1])<np.where((t>=116.74)&(t<=118.98),-.018,-.004)
            # A large new overlap in a different region is a regression even
            # when two surfaces were already intersecting elsewhere.
            worse=((counts>old+60)&(counts>1.5*old)).any(1)
            bad=newly|worse|gear|drop
            log('final selection',iteration=iteration,mesh=int(counts.any(1).sum()),new=int(newly.sum()),
                increased=int(worse.sum()),source=int((gear|drop).sum()))
            if not bad.any():break
            last=u.copy();u*=taper(bad)[:,None]
            changed=(last!=u).any(1)
            if not changed.any():raise RuntimeError('Unchanged pose disagrees with the parent measurement')
            iteration+=1
    dest=OUT/'delivery';save(u,bones,dest)
    np.savez_compressed(OUT/'delivered_scan.npz',model=digest(dest/'candidate.npz'),counts=counts,pairs=pairs,names=names,pts=m.pts)
    np.savez_compressed(OUT/'delivered_source.npz',actual=actual,baseline=base)


def reuse_unchanged_chunks(previous,folder):
    """Reuse encoded footage only where the entire rolling-shutter pose is identical."""
    from review_storage import file_lock
    from contextlib import ExitStack
    with ExitStack() as locks:
        for location in sorted({previous.resolve(), folder.resolve()}):
            locks.enter_context(file_lock(location / ".review-render.lock"))
        _reuse_unchanged_chunks(previous,folder)


def _reuse_unchanged_chunks(previous,folder):
    import shutil
    from zipfile import BadZipFile
    import review_single_motion as render
    from calibration.program_tracking.body_tracking.continuous_skate_mount import ContinuousSkateMount
    cache = render.cache
    receipt_path = previous/'video.json'
    if not receipt_path.is_file():
        return
    try:
        receipt = read_json(receipt_path)
    except (ValueError, OSError):
        return
    if not isinstance(receipt,dict):
        return
    old = receipt.get('render_identity')
    if (not isinstance(old,dict) or old.get('schema') != 'rinkspace.okada-native-render.v1'
            or receipt.get('render_sha256') != cache.identity_digest(old)
            or receipt.get('model_sha256') != old.get('candidate')
            or not receipt.get('source_sha256')
            or receipt['source_sha256'] != old.get('files',{}).get('original',{}).get('sha256')):
        return
    src = cache.chunk_directory(previous, old)
    if not src.is_dir() or not any(src.glob('*.mp4')):
        return
    if (not (previous/'native_nodes.mp4').is_file() or
            cache.digest(previous/'candidate.npz') != old['candidate'] or
            cache.digest(previous/'native_nodes.mp4') != receipt.get('video_sha256')):
        return
    motion = ProgrammeMotion(folder)
    new = render.current_render_identity(folder, motion)
    if {**old, 'candidate':new['candidate']} != new:
        return
    # Only these three bounded corrections have an interval equivalence proof.
    # A change in any other parameter, including unknown layers, needs fresh pixels.
    with np.load(previous/'candidate.npz') as a, np.load(folder/'candidate.npz') as b:
        if set(a.files) != set(b.files):
            return
        changes = set()
        for k in a.files:
            left,right = a[k],b[k]
            if left.dtype != right.dtype or left.shape != right.shape or left.tobytes() != right.tobytes():
                changes.add(k)
        if changes - {'csk_anatomy_controls','csk_pelvis_offset_m','csk_arm_quaternion','csk_arm_quaternion_d1'}:
            return
        regions = []
        if 'csk_anatomy_controls' in changes:
            first, last = ContinuousSkateMount(a).anatomy, ContinuousSkateMount(b).anatomy
            changed = np.any(first.c != last.c, axis=(0,2))
            for i in np.flatnonzero(changed):
                regions.append((first.x[i] if i else -np.inf,
                                first.x[i+1] if i+1<len(changed) else np.inf))
        for prefix, fields in [('pelvis',{'csk_pelvis_offset_m'}),
                               ('arm',{'csk_arm_quaternion','csk_arm_quaternion_d1'})]:
            if changes & fields:
                regions.append(b['csk_'+prefix+'_seconds'][[0,-1]])
    times = motion.ref.times
    halo = np.abs(motion.camera.readout_times(np.arange(len(times))))/2
    changed = np.zeros(len(times), dtype=bool)
    for start, stop in regions:
        changed |= (times+halo >= start) & (times-halo <= stop)
    receipt_sha = cache.digest(receipt_path)
    dst = cache.chunk_directory(folder,new)
    dst.mkdir(exist_ok=True)
    for a in range(0,len(times),144):
        b=min(a+144,len(times))
        if changed[a:b].any():
            continue
        movie = src/f'{a:05d}_{b:05d}.mp4'
        proof = movie.with_suffix('.npz')
        try:
            parent_sha = cache.digest(proof)
            if receipt.get('segment_proofs',{}).get(movie.stem) != parent_sha:
                continue
            rows = cache.chunk_rows(movie,motion.pts[a:b],cache.identity_digest(old),render.check_video)
        except (OSError, ValueError, KeyError, AssertionError, BadZipFile, EOFError):
            continue
        pending = dst/(movie.name+'.incomplete')
        shutil.copyfile(movie,pending)
        dest = dst/movie.name
        with dest.with_suffix('.pending.npz').open('wb') as stream:
            np.savez_compressed(stream,**rows,movie_sha256=cache.digest(pending),
                                measurements_sha256=cache.measurement_digest(rows),
                                render_sha256=cache.identity_digest(new),parent_render_sha256=cache.identity_digest(old),
                                parent_proof_sha256=parent_sha,parent_receipt_sha256=receipt_sha)
        pending.replace(dest)
        dest.with_suffix('.pending.npz').replace(dest.with_suffix('.npz'))



def report(folder):
    key=digest(folder/'candidate.npz')
    baseline_kin=read_json(OUT/(BASE.name+'_kinematics.json'));curr=read_json(OUT/(folder.name+'_kinematics.json'))
    assert curr['model']==key
    with np.load(OUT/'baseline_scan.npz') as z:old=z['counts'];p=z['pairs'];names=z['names']
    scan=OUT/(folder.name+'_player.npz')
    if not scan.is_file():scan=OUT/(folder.name+'_scan.npz')
    if not scan.is_file():scan=OUT/'delivered_scan.npz'
    with np.load(scan) as z:
        assert str(z['model'])==key
        counts=z['counts']
    with np.load(folder/'pixel_errors.npz') as z,np.load(BASE/'pixel_errors.npz') as b:
        assert str(z['model_sha256'])==key
        np.testing.assert_array_equal(z['pts'],b['pts']);t=z['pts']/12800
        with np.load(folder/'result.npz') as state:shot=state['source_shot_ids']
        fg=z['body_iou']-b['body_iou'];gear=np.zeros(len(t),bool);err={}
        for k in ('steel','boot','missed_boot','missed_steel'):
            diff=z[k].astype(float)-b[k];gear|=((np.nan_to_num(diff)>1e-7)|(np.isfinite(b[k])&~np.isfinite(z[k]))).any(1)
            err[k]=[dict(mean_before=float(np.nanmean(b[k][:,side])),mean_after=float(np.nanmean(z[k][:,side])),
                         observed=int(np.isfinite(b[k][:,side]).sum())) for side in (0,1)]
        shot_iou={str(s):float(np.nanmean(fg[shot==s])) for s in np.unique(shot)}
        lutz_iou={f'{a:.2f}-{b:.2f}':float(np.nanmean(fg[(t>=a)&(t<=b)])) for a,b in
                   [(116.74,118.98),(116.74,117.19),(117.19,117.77),(117.77,118.98)]}
        delta=float(np.nanmean(fg));worst=float(np.nanmin(fg))
    lp=[v['jumps']['3Lz']['spine1_step_change_deg']['max'] for v in (baseline_kin,curr)]
    from runner_image_review import WORK
    with np.load(WORK/'visible_programme/wholebody133.npz') as z:ref=z['raw'][:,:17]
    image_joints={};flight_momentum={};lutz_limb_pixels={}
    for p0 in (BASE,folder):
        with np.load(p0/'result.npz') as z:
            e=np.linalg.norm(z['COCO_uv']-ref[:,:,:2],axis=-1)
            e[~np.isfinite(ref[:,:,2])|(ref[:,:,2]<.9)]=np.nan
            image_joints[p0.name]={k:np.nanpercentile(e[s],[50,90]).tolist() for k,s in
                                  [('programme',t>0),('3Lz',(t>=116.74)&(t<=118.98))]}
            lutz=(t>=116.74)&(t<=118.98)
            lutz_limb_pixels[p0.name]={name:dict(n=int(np.isfinite(e[lutz,i]).sum()),
                median_px=float(np.nanmedian(e[lutz,i])),p90_px=float(np.nanpercentile(e[lutz,i],90)))
                for i,name in enumerate(('nose','left_eye','right_eye','left_ear','right_ear','left_shoulder',
                    'right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist','left_hip','right_hip',
                    'left_knee','right_knee','left_ankle','right_ankle'))}
            H=z['com_specific_angular_momentum_world_m2ps']
            values={}
            for name,entry in curr['jumps'].items():
                off,on=entry['flight'];h=H[(t>=off+.02)&(t<=on-.02)];mean=h.mean(0)
                values[name]=dict(mean_world_m2ps=mean.tolist(),rms_deviation_m2ps=float(np.sqrt(np.mean(np.sum((h-mean)**2,axis=1)))))
            flight_momentum[p0.name]=values
    from scipy.optimize import minimize_scalar
    m=ProgrammeMotion(folder);jump_metrics={}
    for name,entry in curr['jumps'].items():
        off,on=entry['flight'];grid=np.linspace(off,on,int(np.ceil((on-off)*200))+1)
        c=m(grid,surface=False)['system_com_m'];peak=int(c[:,2].argmax())
        def negative_height(time):return -float(m([time],surface=False)['system_com_m'][0,2])
        best=minimize_scalar(negative_height,bounds=(grid[max(0,peak-1)],grid[min(peak+1,len(grid)-1)]),
                             method='bounded',options={'xatol':1.e-7})
        jump_metrics[name]=dict(takeoff_source_seconds=off,landing_source_seconds=on,airtime_seconds=on-off,
            com_apex_source_seconds=float(best.x),com_rise_above_takeoff_m=float(-best.fun-c[0,2]),
            com_horizontal_distance_m=float(np.linalg.norm(c[-1,:2]-c[0,:2])),
            ballistic_rms_cm=entry['COM_ballistic_RMS_cm'])
    roots=[];knee_defects={};lutz_phases={}
    for p0 in (BASE,folder):
        with np.load(OUT/(p0.name+'_kinematics.npz')) as z:
            ts=z['t'][2:-2];r=z['root'];acc=np.linalg.norm(r[4:]-2*r[2:-2]+r[:-4],axis=1)/.02**2
            roots.append(np.percentile(acc[(ts>=117.19)&(ts<=117.77)],[50,95,100]).tolist())
            lutz_phases[p0.name]={}
            for name,lo,hi in [('entry',116.74,117.19),('air',117.19,117.77),('exit',117.77,118.98),('whole',116.74,118.98)]:
                ix=(z['t']>=lo)&(z['t']<=hi)
                lutz_phases[p0.name][name]=dict(source_seconds=[lo,hi],
                    local_rotation_step_change_deg_p95_max=np.percentile(z['angular_change'][ix],[95,100]).tolist(),
                    pelvis_relative_joint_accel_mps2_p95_max=np.percentile(z['acc'][ix],[95,100]).tolist())
            if p0==folder:
                signed=z['signed'][::2,:2,0]
                for i,side in enumerate(('left','right')):
                    k=int(np.argmin(signed[:,i]))
                    knee_defects[side]=dict(native_angle_deg=float(signed[k,i]),source_seconds=float(t[k]),
                        native_below_minus35=int((signed[:,i]<-35).sum()))
    w=dict(model=key,parent=digest(BASE/'candidate.npz'),source_frames=len(t),source_gear_regressions=int(gear.sum()),
        source_foreground_iou_mean_delta=delta,source_foreground_iou_worst_delta=worst,shot_iou_delta=shot_iou,
        lutz_iou_delta=lutz_iou,source_per_foot=err,lutz_spine_peak_step_change_deg=lp,
        crossed_exposures=[int(matrix.any(1).sum()) for matrix in (old,counts)],
        triangle_pair_crossings=[int(matrix.sum()) for matrix in (old,counts)],
        newly_crossed_exposures=int((~old.any(1)&counts.any(1)).sum()),
        surface_pairs={str(names[a])+'/'+str(names[b]):[int((v[:,i]>0).sum()) for v in (old,counts)]
                      for i,(a,b) in enumerate(p) if old[:,i].any() or counts[:,i].any()},
        remaining_surface_examples={str(names[a])+'/'+str(names[b]):dict(
            source_seconds=float(t[np.argmax(counts[:,i])]),crossed_triangle_pairs=int(counts[:,i].max()))
            for i,(a,b) in enumerate(p) if counts[:,i].any()},
        remaining_knee_screen=knee_defects,
        knee_exposures=[v['knee_below_minus18_exposures'] for v in (baseline_kin,curr)],
        elbow_exposures=[v['elbow_below_minus24_exposures'] for v in (baseline_kin,curr)],
        source_range=t[[0,-1]].tolist(),mesh_scan=str(scan),source_body_keypoint_errors_px=image_joints,
        lutz_pelvis_acceleration_mps2=roots,flight_specific_angular_momentum=flight_momentum,
        lutz_phases=lutz_phases,lutz_source_keypoints=lutz_limb_pixels,
        jump_metrics=jump_metrics,jump_clock='沿用已登记的原片起落冰时刻，距离和高度由该版连续人体及双鞋质心计算。',
        parent_kinematics=str(OUT/(BASE.name+'_kinematics.json')),
        kinematics=str(OUT/(folder.name+'_kinematics.json')),
        limitations=['单机位观测。身体网格按非邻接解剖分区检查非共面相交，共面接触与相邻蒙皮区域不在计数内。',
                     '碰撞在原片曝光中点核查，动力学另含帧间中点。阈值下的肘膝读数为模型局部轴的筛查指标。'])
    half=OUT/(folder.name+'_half.npz')
    if half.is_file():
        with np.load(OUT/'original_half.npz') as before,np.load(half) as after:
            assert str(before['model'])==w['parent'] and str(after['model'])==key
            np.testing.assert_array_equal(before['pts'],after['pts'])
            h0=before['counts'];h1=after['counts'];fresh=~h0.any(1)&h1.any(1)
            w['between_exposure_surfaces']=dict(samples=len(h0),source_times='midway between original exposures',
                crossed=[int(h.any(1).sum()) for h in (h0,h1)],triangle_pairs=[int(h.sum()) for h in (h0,h1)],
                newly_crossed=int(fresh.sum()),newly_crossed_source_seconds=(after['pts'][fresh]/12800.).tolist(),
                before=str(OUT/'original_half.npz'),after=str(half))
        w['limitations'][1]='全片每 10 毫秒检查网格和运动学，四跳打开阶段额外检查腿和鞋刀。有限采样无法证明任意实数时刻无相交。肘膝读数为模型局部轴的筛查指标。'
    write(folder/'programme_review.json',w)


if __name__=='__main__':
    import sys
    if len(sys.argv)>1:report(Path(sys.argv[1]))
    else:finish()
