"""Refit short, readable runs of original steel using the continuous skate mount."""
from pathlib import Path
import argparse
import json
import shutil

import numpy as np
from scipy.interpolate import CubicSpline

from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from query_single_motion import ProgrammeMotion
from runner_image_review import digest, write
from whole_camera_overlay import row_project


# Consecutive original 1920x1080 readings, relative to the fixed crop origin.
# Each pair gives the rear and front of the visible running line in that frame.
READINGS = [
    (1, (712, 701), 45.36, [
        (47,138,103,131),(55,131,111,125),(62,127,119,122),(68,122,127,118),
        (74,119,135,114),(81,114,142,110),(89,111,150,104),(103,104,166,100),
        (109,101,174,96),(115,98,181,92),(120,96,184,90),(123,94,190,88),
        (120,93,191,87),(120,90,195,83)])
]


def project(model, blade, ids, foot, times, path):
    tau = model.camera.readout_times(ids)
    clock = times[ids, None] + tau[:, None] * np.linspace(-.5, .5, 5)
    state = blade(clock.ravel())
    edges = state['running_edges_m'][:,foot].mean(1)[:,[0,-1]].reshape(len(ids),5,2,3)
    corrected = edges + path(clock)[:,:,None]
    return np.stack([row_project(model.camera,i,p/blade.ratio)[0][:,:2] for i,p in zip(ids,corrected)])


def local_offsets(model, blade, times, foot, origin, start, readings):
    # Fit a smooth world translation of the whole skate in the ice plane.
    # The rotation, vertical path, and skate dimensions are preserved.
    first = int(np.argmin(abs(times-start)))
    ids = np.arange(first-9, first+len(readings)+9)
    clock = times[ids]
    eye = np.eye(len(ids))
    basis = CubicSpline(clock, eye, axis=0, bc_type='clamped')
    def interpolant(values):
        return CubicSpline(clock, values, axis=0, bc_type='clamped')
    zeros = np.zeros((len(ids),3))
    before = project(model,blade,ids,foot,times,interpolant(zeros))
    jac = []
    for axis in (0,1):
        shift = zeros.copy()
        shift[:,axis] = .001
        jac.append((project(model,blade,ids,foot,times,interpolant(shift))-before)/.001)
    jac = np.stack(jac,axis=-1)
    observed = np.asarray(readings).reshape(-1,2,2)+origin
    take = np.arange(len(readings))
    src = take+9
    target = observed[take].mean(1)-before[src].mean(1)
    # Use each marker's own exposure time. Its scanline generally falls between
    # the sample times of the continuous skate trajectory.
    row_clock = clock[src,None]+(before[src,:,1]/1079.-.5)*model.camera.readout_times(ids[src])[:,None]
    b = basis(row_clock)
    design = np.einsum('ipxy,ipj->ixjy',jac[src],b)*.5
    A = [design.reshape(2*len(take),-1)]
    y = [target.ravel()]
    A.append((1.6*np.diff(design,axis=0)).reshape(2*(len(take)-1),-1))
    y.append((1.6*np.diff(target,axis=0)).ravel())
    # The in-plane direction nearly along the camera ray is weakly observed.
    # Suppress rapid motion in that direction during a clear sideways image traverse.
    transverse = jac[:,0,0]
    depth = transverse[:,::-1]*[-1,1]
    depth /= np.maximum(np.linalg.norm(depth,axis=1,keepdims=True),1.e-9)
    prior = np.einsum('ij,ik->ijk',eye,depth).reshape(len(ids),-1)
    A.append(160*prior)
    y.append(np.zeros(len(ids)))
    def equation(matrix,rhs,scale):
        A.append(np.kron(matrix,np.eye(2))*scale)
        y.append(rhs.ravel()*scale)
    # Let the surrounding world-velocity and curvature continue into the fit.
    # For a physical corner, the measured steel remains the dominant term.
    current = blade(clock)['running_edges_m'][:,foot].mean((1,2))[:,:2]
    for order, strength in ((2,68.),(3,150.)):
        delta = np.diff(eye,n=order,axis=0)
        equation(delta,-delta@current,strength)
    equation(eye,np.zeros((len(ids),2)),11.)
    margin = np.r_[0:5,len(ids)-5:len(ids)]
    equation(eye[margin],np.zeros((len(margin),2)),2400.)
    xy = np.linalg.lstsq(np.vstack(A),np.concatenate(y),rcond=None)[0].reshape(-1,2)
    shift = np.c_[xy,np.zeros(len(xy))]
    shift[margin] = 0
    return ids,shift,dict(foot=foot,source_time=start,crop_xy=origin,readings=readings,
                         max_world_translation_m=float(np.linalg.norm(shift,axis=1).max()),
                         before_midpoint_px=np.linalg.norm(target,axis=1).tolist())


def run(source,destination):
    destination.mkdir(parents=True,exist_ok=True)
    model = ProgrammeMotion(source)
    blade = BladeTrajectory(source/'trajectory.npz')
    times = model.pts/12800.
    shift = np.zeros((len(times),2,3))
    notes = []
    for f,crop,sec,rows in READINGS:
        ids,offsets,note = local_offsets(model,blade,times,f,crop,sec,rows)
        shift[ids,f] = offsets
        notes.append(note)
    provenance = dict(parent_sha256=digest(source/'candidate.npz'),source_seconds=times[[0,-1]].tolist(),
                      source=str(source/'source.json'),method_sha256=digest(Path(__file__)),windows=notes)
    meta = json.loads((source/'fit_summary.json').read_text('utf8'))
    meta['visible_source_motion_refit']['local_visible_steel']=provenance
    doc = json.loads((source/'source.json').read_text('utf8'))
    doc['single_programme_joint_trajectory']=meta
    write(destination/'fit_summary.json',meta)
    write(destination/'source.json',doc)
    for name in ('candidate','trajectory'):
        with np.load(source/(name+'.npz')) as z:
            packet=dict(z)
        np.testing.assert_allclose(packet['csk_sample_times'][:,0],times-times[0],atol=1.e-9)
        packet['csk_origin']=packet['csk_origin']+shift
        if name=='candidate':
            packet.update(source_evidence_sha256=digest(destination/'source.json'),
                          joint_source_fit_json=json.dumps(meta['visible_source_motion_refit']))
        else:
            packet['candidate_sha256']=digest(destination/'candidate.npz')
        np.savez_compressed(destination/(name+'.npz'),**packet)
    for name in ('modes.npz','visible_observations.npz'):
        shutil.copy2(source/name,destination/name)
    final = BladeTrajectory(destination/'trajectory.npz')
    new_model = ProgrammeMotion(destination)
    for note,(foot,crop,start,rows) in zip(notes,READINGS):
        ids=np.argmin(abs(times-start))+np.arange(len(rows))
        now=project(new_model,final,ids,foot,times,lambda ts:np.zeros((*ts.shape,3)))
        target=np.asarray(rows).reshape(-1,2,2)+crop
        note['after_midpoint_px']=np.linalg.norm((now-target).mean(1),axis=-1)[np.isfinite(target[:,0,0])].tolist()
    write(destination/'local_steel_fit.json',dict(candidate_sha256=digest(destination/'candidate.npz'),**provenance))
    for note in notes:
        print(note['source_time'],note['max_world_translation_m'],[(k,np.round(note[k],1)) for k in ('before_midpoint_px','after_midpoint_px')],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('destination',type=Path)
    args=cli.parse_args()
    run(args.source,args.destination)
