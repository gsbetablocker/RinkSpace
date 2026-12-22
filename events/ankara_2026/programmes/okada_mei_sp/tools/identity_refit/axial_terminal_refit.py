"""Realize end-on source terminal tracks through crossing and leg extension."""
import json
import shutil

import numpy as np
from scipy.interpolate import BSpline, CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import spsolve

from axial_steel import OUT,PARENT,log
from query_single_motion import ProgrammeMotion
from runner_image_review import digest,write


# Follow the right laced toe across the left boot, and the single visible
# rear post of the left shoe. All coordinates refer to the unpainted source.
TRACKS=[
    (1,-1,[(25.74,1006,961),(25.78,1041,961),(25.80,1064,964),
           (25.82,1082,965),(25.88,1146,968),(25.92,1161,973),(25.96,1181,969)]),
    (0,0,[(134.96,1178,835),(135.00,1178,832),(135.04,1173,831),
          (135.08,1165,830),(135.16,1157,835),(135.20,1155,835),(135.24,1159,833)]),
]


def fit(source,destination):
    destination.mkdir(exist_ok=True)
    key=digest(source/'candidate.npz')
    with np.load(source/'axial_reprojection.npz') as z:
        assert str(z['model'])==key
        line=z['uv'];t=z['pts']/12800.
    with np.load(OUT/'geometry.npz') as z:jac=z['jac']
    m=ProgrammeMotion(source)
    with np.load(source/'trajectory.npz') as z:
        origin=z['csk_origin'].copy();R=z['csk_rotation'];anchor=z['csk_anchor']
        reach=np.linalg.norm(z['csk_bones'][1:],axis=-1).sum(0)*float(z['csk_ratio'])
        knots=z['knots'];ratio=float(z['csk_ratio'])
    root=np.zeros((len(t),3))
    for side,station,readings in TRACKS:
        data=np.array(readings);a,b=data[[0,-1],0]
        ix=np.flatnonzero((t>=a-.22)&(t<=b+.22))
        clock=t[ix];q=m(clock,surface=False)
        hips=q['native22_m'][:,1:3];ankle=q['native22_m'][:,7:9]
        # Interpolate terminal motion on the broadcast clock. Never propagate
        # a single-ended line past the interval over which identity was read.
        inside=(clock>=a-1.e-7)&(clock<=b+1.e-7)
        xy=PchipInterpolator(data[:,0],data[:,1:],axis=0)(clock[inside].clip(a,b))
        delta=xy-line[ix[inside],side,station]
        smooth=gaussian_filter1d(delta,.78,axis=0,mode='nearest')
        residual=np.stack([np.interp(clock,clock[inside],v) for v in smooth.T],axis=1)
        u=np.clip(1.-np.maximum.reduce([a-clock,clock-b,np.zeros(len(ix))])/.205,0.,1.)
        phase=u**3*(10+u*(-15+6*u))
        change=np.einsum('nij,nj->ni',np.linalg.pinv(jac[ix,side,station]),residual*phase[:,None])
        desired=ankle.copy();desired[:,side]+=change
        # Both legs share one pelvis. If a corrected ankle exceeds reach,
        # move the pelvis as little as possible to realize that observation.
        # Leave the opposite skate on its fitted material trajectory.
        pelvis=np.zeros((len(ix),3))
        for _ in range(10):
            for f in (side,1-side):
                arm=desired[:,f]-hips[:,f]-pelvis
                dist=np.linalg.norm(arm,axis=1);excess=np.maximum(dist-reach[f]+.0001,0)
                pelvis+=arm*excess[:,None]/np.maximum(dist[:,None],1.e-8)
        root[ix]+=gaussian_filter1d(pelvis,1.15,axis=0)*phase[:,None]
        actual_o=ankle[:,side]-np.einsum('nij,j->ni',R[ix,side],anchor[side])
        origin[ix,side]+=change+phase[:,None]*(actual_o-origin[ix,side])
    gr=(knots[1:-3]+knots[2:-2]+knots[3:-1])/3
    dt=t-t[0];values=CubicSpline(dt,root,axis=0,bc_type='natural')(gr.clip(dt[0],dt[-1]))
    controls=spsolve(BSpline.design_matrix(gr,knots,3).tocsc(),values/ratio)
    # Outside both source neighbourhoods the incremental root polynomial is
    # identically zero, including its knots and control support.
    keep=np.zeros(len(gr),bool)
    for _,_,rr in TRACKS:keep|=(gr+t[0]>=rr[0][0]-.30)&(gr+t[0]<=rr[-1][0]+.30)
    controls[~keep]=0
    desc=dict(input_sha256=key,source_tracks=TRACKS,source_sha256=digest(source/'axial_targets.npz'))
    summary=json.loads((source/'fit_summary.json').read_text('utf8'))
    summary['axial_steel_refit']['terminal_reach']=desc
    doc=json.loads((source/'source.json').read_text('utf8'));doc['single_programme_joint_trajectory']=summary
    write(destination/'source.json',doc);write(destination/'fit_summary.json',summary)
    for name in ('candidate','trajectory'):
        with np.load(source/(name+'.npz')) as z:packet=dict(z)
        packet['csk_origin']=origin
        if name=='candidate':
            packet['source_evidence_sha256']=digest(destination/'source.json')
            packet['axial_steel_fit_json']=json.dumps(summary['axial_steel_refit'])
            for k in ('absolute_position_controls','absolute_seed_position_controls'):packet[k]+=controls
        else:
            packet['candidate_sha256']=digest(destination/'candidate.npz');packet['position']+=controls
        tmp=destination/(name+'.pending.npz');np.savez_compressed(tmp,**packet);tmp.replace(destination/(name+'.npz'))
    for name in ('modes.npz','visible_observations.npz','axial_targets.npz'):
        shutil.copy2(source/name,destination/name)
    log('terminal_reach_saved',parent=key,sha256=digest(destination/'candidate.npz'),folder=str(destination))


if __name__=='__main__':
    fit(OUT/'reviewed',OUT/'terminal_fit')
