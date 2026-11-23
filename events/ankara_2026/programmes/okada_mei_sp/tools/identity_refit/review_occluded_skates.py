"""Compare native projections with the exposed left skate at the two crossings."""
import argparse
from pathlib import Path
import subprocess
import av
import cv2
import numpy as np
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK, digest, write
from visible_skate_input import READINGS
from whole_camera_overlay import row_project
from review_storage import review_commit


# Additional manual readings on the unpainted broadcast. Nearby exposures
# contribute optical flow to the fit, so these are not independent blind clips.
NEIGHBOURS = {
    47.20: ((994,939),(1000,944),[(955.5,954.5),(974.5,953.5),(989.5,951)]),
    47.28: ((998.5,943),(1003.5,948.5),[(980,957.5),(991,956)]),
    187.48: ((1112,906.5),(1120,915),[(1092.5,915.5),(1107.5,915.5)]),
    187.54: ((1128,903),(1136.5,911.5),[(1104,910.5),(1122,911.5)]),
}


def measure(motion, renderer, seconds, toe, pick, trace):
    index = int(np.searchsorted(motion.pts,round(seconds*12800)))
    assert motion.pts[index] == round(seconds*12800)
    times = seconds + motion.camera.readout_times(np.array([index]))[0]*np.linspace(-.5,.5,5)
    _, nodes, centerline = motion.nodes(times)
    points = np.concatenate([nodes[:,0],centerline[:,0]],axis=1)
    pr, _ = row_project(motion.camera,index,points)
    line = pr[6:,:2]
    edges = np.diff(line,axis=0)
    delta = np.asarray(trace)[:,None] - line[None,:-1]
    fraction = np.clip((delta*edges).sum(-1)/np.maximum((edges*edges).sum(-1),1.e-12),0,1)
    errors = np.linalg.norm(delta-fraction[...,None]*edges,axis=-1)
    # The fixed centre of the toe cap and the visible leather outline are
    # distinct quantities. Exclude any silhouette belonging to the front skate.
    mask=renderer.masks([index])[0]
    curves,_=cv2.findContours((mask==2).astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    toe_rim=None
    if curves:
        pixels=np.concatenate(curves)[:,0]
        length=np.linalg.norm(pr[1,:2]-pr[2,:2])
        pixels=pixels[np.linalg.norm(pixels-pr[1,:2],axis=1)<.20*length]
        if len(pixels):toe_rim=float(np.min(np.linalg.norm(pixels-toe,axis=1)))
    return dict(toe_px=float(np.linalg.norm(pr[1,:2]-toe)),pick_px=float(np.linalg.norm(pr[5,:2]-pick)),
                visible_toe_outline_distance_px=toe_rim,
                steel_distances_px=errors.min(1).tolist(),steel_mean_px=float(errors.min(1).mean()),
                toe_uv=pr[1,:2].tolist(),pick_uv=pr[5,:2].tolist(),heel_uv_inferred=pr[2,:2].tolist())


def compare(folder):
    readings = NEIGHBOURS.copy()
    for sec in (47.24,187.50):
        row = READINGS[sec]
        readings[sec] = (row[1],row[2],row[4:])
    old, new = ProgrammeMotion(WORK/'skating_motion'), ProgrammeMotion(folder)
    from joint_review import Model
    renderers=[Model(old.folder),Model(new.folder)]
    summary = []
    for sec,(toe,pick,trace) in sorted(readings.items()):
        summary.append(dict(seconds=sec,source_pts=round(sec*12800),source=dict(toe=toe,pick=pick,trace=trace),
                            used_as_manual_anchor=sec in READINGS,previous=measure(old,renderers[0],sec,toe,pick,trace),
                            current=measure(new,renderers[1],sec,toe,pick,trace)))
    with np.load(folder/'visible_observations.npz') as obs:
        counts = obs['affected'].sum(0).tolist()
    def motion_readings(model):
        from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
        state=BladeTrajectory(model.folder/'trajectory.npz')
        rows=[]
        for start,end in [(46.96,47.46),(187.20,187.80)]:
            times=model.pts[(model.pts>=round(start*12800))&(model.pts<=round(end*12800))]/12800.
            origin=state(times)['origin_m'][:,0]
            v=np.diff(origin,axis=0)/np.diff(times)[:,None]
            change=np.linalg.norm(np.diff(v,axis=0),axis=1)
            j=int(change.argmax())
            rows.append(dict(source_seconds=[start,end],largest_velocity_change_mps=float(change[j]),
                             seconds=float(times[j+1]),median_speed_mps=float(np.median(np.linalg.norm(v,axis=1)))))
        return rows
    write(folder/'occlusion_review.json',dict(model_sha256=digest(folder/'candidate.npz'),
          previous_sha256=digest(old.folder/'candidate.npz'),affected_foot_exposures=counts,frames=summary,
          motion_in_world_coordinates=dict(previous=motion_readings(old),current=motion_readings(new))))
    for r in summary:
        print(r['seconds'],[(k,round(r['previous'][k],1),round(r['current'][k],1))
              for k in ('toe_px','pick_px','steel_mean_px')],flush=True)


def clips(folder):
    with review_commit(folder.resolve()):
        _clips(folder)


def _clips(folder):
    source = folder/'native_nodes.mp4'
    records = []
    windows=[(46.60,47.72,'overlap_47'),(186.98,188.12,'overlap_187')]
    if (folder/'axial_review.json').is_file() or (folder/'body_rotation_review.json').is_file():
        windows.insert(0,(51.94,53.46,'left_glide_52'))
    if (folder/'rail_review.json').is_file() or (folder/'body_rotation_review.json').is_file():
        windows.insert(0,(26.50,27.40,'opening_right'))
        windows.append((156.30,158.22,'turned_right'))
    if (folder/'programme_marks.npz').exists() or (folder/'blade_motion_review.json').exists():
        windows.extend([(73.28,74.08,'free_blade_73'),(89.60,90.60,'grip_90'),(118.40,119.14,'landing_118'),
                        (132.38,132.98,'cross_132'),(137.60,139.12,'turn_138')])
    for start,end,name in windows:
        count = round((end-start)*50)+1
        dst = folder/(name+'.mp4')
        tmp = dst.with_suffix('.part.mp4')
        subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{start-22.12:.2f}','-i',str(source),
                        '-t',f'{count/50:.2f}','-map','0:v:0','-map','0:a:0','-c:v','libx264','-crf','16',
                        '-preset','fast','-threads','3','-c:a','aac','-movflags','+faststart',str(tmp)],check=True)
        with av.open(str(tmp)) as media:
            v = media.streams.video[0]
            assert (v.width,v.height,v.average_rate)==(1920,1080,50) and len(media.streams.audio)==1
            assert sum(1 for _ in media.decode(v))==count
        tmp.replace(dst)
        records.append(dict(path=str(dst),sha256=digest(dst),source_first_last_seconds=[start,end],frames=count))
    write(folder/'crossing_videos.json',dict(parent_video_sha256=digest(source),clips=records))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--clips',action='store_true')
    cli.add_argument('--model',type=Path)
    args = cli.parse_args()
    (clips if args.clips else compare)(args.model or ProgrammeMotion().folder)
