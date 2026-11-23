"""Measure whole-programme blade wobble and the motion of the visible original steel."""
import json
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK, digest, write
from visible_motion_pixels import PARENT, OUT
from blade_motion_refit import motions
from pathlib import Path
from motion_overlay import moving_projection
from whole_camera_overlay import row_project
from calibration.program_tracking.body_tracking.rebuild_exposure_body import MovingBodyProjectionDomainError


def stat(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    if not len(x):return dict(count=0)
    return dict(count=len(x),median=float(np.median(x)),p95=float(np.percentile(x,95)),p99=float(np.percentile(x,99)),maximum=float(x.max()))


def wedge_angle(a,b):
    return (np.rad2deg(a-b)+90)%180-90


def source_distances(curve,source):
    v=curve[:,:,1:]-curve[:,:,:-1]
    d=source[:,:,:,None]-curve[:,:,None,:-1]
    frac=np.clip((d*v[:,:,None]).sum(-1)/np.maximum(1.e-10,(v*v).sum(-1)[:,:,None]),0,1)
    e=d-frac[...,None]*v[:,:,None];k=np.nan_to_num((e*e).sum(-1),nan=np.inf).argmin(-1)
    i,f,j=np.indices(k.shape)
    return np.linalg.norm(e[i,f,j,k],axis=-1)


def held_material(m,b,t,evidence=OUT):
    with np.load(evidence/'tracked_material_map.npz') as z:
        assert str(z['source_raster_sha256'])==digest(evidence/'source_raster.npz')
        xyz=z['local_m'].reshape(len(t),2,2,32,3)[:,:,:,1::3].reshape(len(t),2,-1,3)
    with np.load(evidence/'tracked_steel.npz') as z:
        uv=z['flow'][:,:,:,1::3];good=z['weight'][:,:,:,1::3]>.25
    residual=np.empty_like(good,dtype=float)
    for ii in np.array_split(np.arange(len(t)-1),90):
        pixels=[]
        for step in (0,1):
            frames=ii+step
            tau=m.camera.readout_times(frames)
            clock=np.clip(t[frames,None]+tau[:,None]*np.linspace(-.5,.5,5),t[0],t[-1])
            state=b(clock.ravel())
            r=state['boot_rotation'].reshape(len(ii),5,2,3,3)
            o=state['origin_m'].reshape(len(ii),5,2,1,3)
            series=(o+np.einsum('ntfij,nfkj->ntfki',r,xyz[ii])).reshape(len(ii),5,-1,3)/b.ratio
            try:p=moving_projection(m.camera,series,frames)['uv']
            except MovingBodyProjectionDomainError:p=np.stack([row_project(m.camera,k,s)[0][:,:2] for k,s in zip(frames,series)])
            pixels.append(p.reshape(len(ii),2,2,-1,2))
        residual[ii]=np.linalg.norm(pixels[1]-pixels[0]-uv[ii],axis=-1)
    return residual,good


def run(destination=OUT,parent=PARENT,evidence=OUT):
    with np.load(destination/'blade_paths.npz') as z:
        t=z['source_seconds'];s=z['support'];shot=z['shot'];series={k:z[k] for k in ('previous','current')}
        assert str(z['current_sha256'])==digest(destination/'candidate.npz') and str(z['previous_sha256'])==digest(parent/'candidate.npz')
    with np.load(WORK/'source_steel.npz') as z:observed=z['uv']
    with np.load(WORK/'visible_programme/visible_observations.npz') as z:overlap=z['affected'].astype(bool)
    seen=np.isfinite(observed).all(-1);count=seen.sum(-1)
    obs=np.nan_to_num(observed);centre=obs.sum(2)/np.maximum(count,1)[...,None]
    diff=(obs-centre[:,:,None])*seen[...,None];cov=diff.swapaxes(-1,-2)@diff
    eigen,axes=np.linalg.eigh(cov);along=axes[...,-1]
    sproj=(diff*along[:,:,None]).sum(-1)
    width=sproj.max(-1)-sproj.min(-1)
    usable=(count>=3)&(width>=14)&(eigen[:,:,1]>20*np.maximum(.01,eigen[:,:,0]))&~overlap
    heading=np.arctan2(along[...,1],along[...,0])
    packet={};report=dict(source_seconds=t[[0,-1]].tolist(),exposures=len(t),previous=digest(parent/'candidate.npz'),current=digest(destination/'candidate.npz'))
    doc=json.loads((Path(__file__).resolve().parents[2]/'action_timeline_1119.json').read_text('utf8'))
    reads=json.loads((destination/'fit_summary.json').read_text('utf8'))['visible_source_motion_refit']['extra_steel_readings']
    for tag,folder in [('previous',parent),('current',destination)]:
        p=series[tag];m=ProgrammeMotion(folder);b=BladeTrajectory(folder/'trajectory.npz')
        rail=m.ref.binding.packet()['edges'].mean(0)[::4]
        line,_,orientation=motions(m,b,t,np.tile(rail[None],(2,1,1))*b.ratio)
        tracked,track_valid=held_material(m,b,t,evidence)
        adjacent=orientation[1:]@orientation[:-1].swapaxes(-1,-2)
        turn=np.rad2deg(Rotation.from_matrix(adjacent.reshape(-1,3,3)).as_rotvec().reshape(-1,2,3))
        angular_wobble=np.linalg.norm(turn-savgol_filter(turn,13,3,axis=0),axis=-1)
        rail_dist=source_distances(line,observed)
        native_reads=[]
        for sec,f,xy,band in reads:
            i=int(np.argmin(abs(t-sec)))
            dist=source_distances(line[i:i+1,f:f+1],np.asarray(xy)[None,None])[0,0]
            native_reads.append(dict(seconds=sec,foot=('left','right')[f],distance_px=dist.tolist(),reading_band_px=band))
        report[tag+'_additional_marks']=native_reads
        # Fit direction to the section actually visible on the original broadcast.
        axis_len=np.linalg.norm(line-centre[:,:,None],axis=-1)
        neighbours=np.argsort(axis_len,axis=2)[:,:,:5]
        a=line[np.arange(len(t))[:,None,None],np.arange(2)[None,:,None],neighbours]
        delta=a-a.mean(2,keepdims=True);_,ax=np.linalg.eigh(delta.swapaxes(-1,-2)@delta)
        model_angle=np.arctan2(ax[...,1,-1],ax[...,0,-1]);angle=wedge_angle(model_angle,heading)
        normal=along[...,::-1]*[-1,1]
        # Signed error relative to the straight visible steel segment. Changes in
        # this error include a model jumping away from a moving source blade.
        near=line[np.arange(len(t))[:,None],np.arange(2)[None],neighbours[:,:,0]]
        offset=((near-centre)*normal).sum(-1)
        sign=np.where((normal[1:]*normal[:-1]).sum(-1)>0,1,-1)
        common=usable[:-1]&usable[1:]&(shot[1:,None]==shot[:-1,None])&(np.abs(wedge_angle(heading[1:],heading[:-1]))<25)
        delta_px=np.abs(offset[1:]*sign-offset[:-1])
        tilt_change=np.abs((angle[1:]-angle[:-1]+90)%180-90)
        fast=p-savgol_filter(p,13,3,axis=0)
        slower=p-savgol_filter(p,23,3,axis=0)
        dv=np.linalg.norm(p[2:]-2*p[1:-1]+p[:-2],axis=-1)/.02
        jerk=np.linalg.norm(np.diff(p,3,axis=0),axis=-1)/.02
        parts={}
        for f,side in enumerate(('left','right')):
            rows={}
            for label,mask in [('all',np.ones(len(t),bool)),('support',s[:,f]),('free',~s[:,f])]:
                stable=np.convolve(mask.astype(int),np.ones(13,int),'same')==13
                one={}
                for k,material in enumerate(('tail','middle','tooth')):
                    high=np.linalg.norm(fast[:,f,k],axis=-1)*100
                    medium=np.linalg.norm(slower[:,f,k],axis=-1)*100
                    one[material]=dict(short_residual_cm=stat(high[stable]),broad_residual_cm=stat(medium[stable]),
                                     speed_change_mps=stat(dv[stable[1:-1],f,k]),change_of_speed_change_mps=stat(jerk[stable[1:-2],f,k]))
                one['rotation_residual_deg_per_exposure']=stat(angular_wobble[stable[:-1]&stable[1:],f])
                rows[label]=one
            rows['source_steel']=dict(source_to_curve_px=stat(rail_dist[:,f][usable[:,f]]),
                normal_error_change_px=stat(delta_px[:,f][common[:,f]]),
                angle_error_change_deg=stat(tilt_change[:,f][common[:,f]]),abs_angle_error_deg=stat(np.abs(angle[:,f][usable[:,f]])))
            rows['held_source_motion']={}
            for k,label in enumerate(('boot','steel')):
                values=tracked[:,f,k][track_valid[:,f,k]]
                rows['held_source_motion'][label]=dict(stat(values),over10=int((values>10).sum()),over20=int((values>20).sum()))
            parts[side]=rows
        report[tag+'_metrics']=parts
        phase=[]
        for row in doc['phases']:
            i=(t*12800>=row['first_pts']-.01)&(t*12800<row['stop_pts_exclusive']-.01)
            phase.append(dict(action=row['action'],id=row['id'],left=stat(np.linalg.norm(fast[i,0],axis=-1)*100),right=stat(np.linalg.norm(fast[i,1],axis=-1)*100)))
        report[tag+'_phases']=phase
        packet[tag+'_normal_error_px']=offset;packet[tag+'_angle_error_deg']=angle
        packet[tag+'_material_residual_m']=fast;packet[tag+'_angular_residual_deg']=angular_wobble
        packet[tag+'_held_material_flow_px']=tracked
    report['definition']='3D residuals are distances from a local cubic in 13 or 23 native exposures. They include genuine rapid movement. Support/free metrics use uninterrupted native windows. Original steel direction and perpendicular displacement use distinct visible traced segments in adjacent native exposures.'
    report['material_readback_role']='每组三个空间采样中的第二个未进入位移损失。已查看此前候选在这些采样的结果并据此修订方法，这些数值是同片回归复测。'
    previous=packet['previous_held_material_flow_px'][:,:,1]
    current=packet['current_held_material_flow_px'][:,:,1]
    valid=track_valid[:,:,1]
    report['remaining_steel_motion_over10px']=[
        dict(source_seconds=float(t[i]),next_source_seconds=float(t[i+1]),source_pts=int(round(t[i]*12800)),
             foot=('left','right')[f],patch_index=int(1+3*k),previous_error_px=float(previous[i,f,k]),
             current_error_px=float(current[i,f,k]),same_foot_steel_errors_px=current[i,f][valid[i,f]].tolist())
        for i,f,k in zip(*np.where(valid&(current>10)))]
    np.savez_compressed(destination/'blade_transport_series.npz',pts=np.rint(t*12800).astype('i8'),same_visible_steel=common,source_visible=usable,
                        previous=report['previous'],current=report['current'],held_track_valid=track_valid,**packet)
    write(destination/'blade_transport_review.json',report)
    for side in ('left','right'):
        print(side,[(tag,round(report[tag+'_metrics'][side]['all']['middle']['short_residual_cm']['p95'],2),report[tag+'_metrics'][side]['source_steel']) for tag in ('previous','current')],flush=True)


if __name__=='__main__':run()
