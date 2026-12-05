"""Recover an ice-fixed kneeling support from source pixels in the registered camera."""
import json

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from .action_clip_input import _sha256
from .programme_ice_brush import materials, surface
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion


def contact_centres(motion, frames):
    """Average the lowest patch of the posed skin on each knee, in world metres."""
    state=motion(motion.times[frames])
    result=[]
    for side in (0,1):
        material=materials(motion.packet,side,side)
        skin=surface(state,motion.packet,material)[:,material[3]:]
        height=skin[:,:,2]
        weight=np.exp(-(height-height.min(1,keepdims=True))/.003)
        result.append((weight[:,:,None]*skin).sum(1)/weight.sum(1,keepdims=True))
    return np.stack(result,axis=1)


def inputs(reg,path,reads):
    record,pts,_,camera=calibration(reg)
    motion=ProgrammeMotion(path)
    doc=json.loads(reads.read_text(encoding='utf8'))
    if (doc['source_sha256']!=record['source']['sha256'] or
            doc['source_sha256']!=str(motion.packet['source_sha256']) or
            str(motion.packet['camera_sha256'])!=record['camera']['sha256']):
        raise ValueError('Kneeling observation, camera and motion must use the same source')
    np.testing.assert_array_equal(pts,motion.packet['pts'])
    np.testing.assert_array_equal(doc['time_base'],motion.packet['time_base'])
    rows=doc['samples'];ids=np.searchsorted(pts,[r['pts'] for r in rows])
    if (np.any(ids>=len(pts)) or np.any(np.diff(ids)<=0) or
            not np.array_equal(pts[ids],[r['pts'] for r in rows]) or
            not np.all(camera.shot_ids[ids]==doc['shot'])):
        raise ValueError('Knee observations outside the named shot or off the exposure clock')
    return motion,camera,doc,ids


def ice_xy(camera,frames,uv,initial):
    scale=camera.info['metres_per_scene_unit']
    point=np.column_stack((initial,np.zeros(len(frames))))
    for _ in range(5):
        image,jac=camera.with_jacobian(point[:,None]/scale,frames)
        point[:,:2]+=np.linalg.solve(jac[:,0,:,:2]/scale,(uv-image[:,0])[:,:,None])[:,:,0]
    return point[:,:2]


def fit(reg,out,path,reads,version,*,resettle=False):
    motion,cam,doc,ids=inputs(reg,path,reads)
    t=motion.times;rows=doc['samples']
    frames=np.flatnonzero((cam.shot_ids==doc['shot'])&(t<=t[ids[-1]]+1.05))
    if not np.array_equal(frames,np.arange(frames[0],frames[-1]+1)):
        raise ValueError('Opening support traverses a cut')
    contact=contact_centres(motion,frames)
    jj=ids-frames[0]
    paired=np.array([len(r['knee_ice_uv'])==2 for r in rows])
    train=np.array([r['role']=='fit' for r in rows])
    marks=np.array([np.mean(r['knee_ice_uv'],axis=0) for r in rows])
    start=contact[jj].mean(1)[:,:2]
    xy=ice_xy(cam,ids,marks,start)
    scale=cam.info['metres_per_scene_unit']
    fixed=paired&train&(t[ids]<=doc['stationary_pair_until_s'])
    def pixels(anchor):
        pts=np.broadcast_to(np.r_[anchor,0.],(sum(fixed),1,3))
        return (cam.project(pts/scale,ids[fixed])[:,0]-marks[fixed]).ravel()
    anchor=least_squares(pixels,np.median(xy[fixed],axis=0),loss='soft_l1',f_scale=doc['knee_uncertainty_px']).x
    # The release transfers support to the right knee. Estimate that knee's
    # own ice position independently; the two knees have distinct footprints.
    right=~paired&train&(t[ids]<=doc['stationary_right_until_s'])
    right_anchor=np.median(xy[right],axis=0)
    sec=t[frames]
    u=np.clip((sec-doc['stationary_pair_until_s'])/(t[ids[~paired][0]]-doc['stationary_pair_until_s']),0,1)
    u=u**3*(10-15*u+6*u*u)
    rel=contact.mean(1)[:,:2]*(1-u[:,None])+u[:,None]*contact[:,1,:2]
    target=anchor+u[:,None]*(right_anchor-anchor)
    offset=target-gaussian_filter1d(rel,2.,axis=0,mode='nearest')
    # Use the photographed moving support on exit and rejoin the original
    # global root with zero endpoint slope after the knee has left the ice.
    release=doc['stationary_right_until_s']
    keep=~paired&train&(t[ids]>release)
    knots=np.r_[release,t[ids[keep]],sec[-1]-.20,sec[-1]]
    value=np.vstack((np.array([np.interp(release,sec,offset[:,axis]) for axis in (0,1)]),
                     xy[keep]-contact[jj[keep],1,:2],[0.,0.],[0.,0.]))
    after=sec>release
    offset[after]=PchipInterpolator(knots,value,axis=0)(sec[after])
    offset=gaussian_filter1d(offset,2.,axis=0,mode='nearest')
    if resettle:
        if str(motion.packet.get('stationary_knee_reads_sha256',''))!=_sha256(reads):
            raise ValueError('Refitting the posed contact requires the original knee evidence')
        # Once the articulated body is fitted, only the residual at the
        # supported skin patch remains. Leave the photographed exit glide alone.
        offset=gaussian_filter1d(target-rel,.85,axis=0,mode='nearest')
        fade=np.clip((sec-release)/(t[ids[keep]][0]-release),0,1)
        offset*=1-(fade**3*(10-15*fade+6*fade**2))[:,None]
    p=dict(motion.packet);root=p['pelvis_world_m'].copy();root[frames,:2]+=offset
    dest=path.parent/(version+'.npz')
    write_packet(dest,**dict(p,pelvis_world_m=root,stationary_knee_reads_sha256=_sha256(reads),
                             stationary_knee_parent_sha256=_sha256(path),stationary_knee_xy_m=anchor))
    with np.load(path.parent/(path.stem+'_phase.npz')) as phase:
        write_packet(dest.parent/(version+'_phase.npz'),**dict(phase))
    log(out,'stationary_knee_source_fit',path=str(dest),parent=_sha256(path),anchor_xy_m=anchor.tolist(),
        right_xy_m=right_anchor.tolist(),source_range_s=sec[[0,-1]].tolist(),frames=len(frames))
    return dest


def review(reg,path,reads):
    from scipy.spatial.distance import pdist
    motion,camera,doc,ids=inputs(reg,path,reads)
    rows=doc['samples'];t=motion.times
    frames=np.flatnonzero((camera.shot_ids==doc['shot'])&(t<=t[ids[-1]]+.15))
    contacts=contact_centres(motion,frames)
    paired=t[frames]<=doc['stationary_pair_until_s']
    right=(t[frames]>doc['stationary_pair_until_s'])&(t[frames]<=doc['stationary_right_until_s'])
    scale=camera.info['metres_per_scene_unit']
    uv=camera.project(contacts[ids-frames[0]]/scale,ids)
    errors=[]
    for i,row in enumerate(rows):
        point=uv[i].mean(0) if len(row['knee_ice_uv'])==2 else uv[i,1]
        residual=np.linalg.norm(point-np.mean(row['knee_ice_uv'],axis=0))
        errors.append(dict(pts=row['pts'],role=row['role'],error_px=float(residual)))
    report=dict(source_sha256=doc['source_sha256'],parameter_sha256=_sha256(path),reads_sha256=_sha256(reads),
                paired_source_s=t[frames[paired]][[0,-1]].tolist(),
                paired_contact_xy_diameter_m=float(pdist(contacts[paired,:,:2].mean(1)).max()),
                paired_xy_radius_90pct_m=float(np.quantile(np.linalg.norm(contacts[paired,:,:2].mean(1)-
                                           np.median(contacts[paired,:,:2].mean(1),axis=0),axis=1),.90)),
                right_source_s=t[frames[right]][[0,-1]].tolist(),
                right_contact_xy_diameter_m=float(pdist(contacts[right,1,:2]).max()),
                pelvis_xy_diameter_m=float(pdist(motion.packet['pelvis_world_m'][frames[paired],:2]).max()),
                samples=errors)
    path.with_suffix('').mkdir(exist_ok=True)
    (path.with_suffix('')/'stationary_knee_review.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report
