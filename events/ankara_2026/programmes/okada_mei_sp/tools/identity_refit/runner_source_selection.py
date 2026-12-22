"""Retain complete continuous body pose proposals where native projected evidence supports them."""
import json
import shutil
import sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
from runner_ground_ik import ROOT,WORK,OBS,read_json,write,digest,prepared,bind,save
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve,_exp,_log
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference,curve_metadata
from calibration.program_tracking.body_tracking.bone_axial_rotation import BoneAxialRotation


def bounded(value,scale):
    value=np.nan_to_num(value,nan=0.,posinf=scale*4)
    return scale*np.arcsinh(value/scale)


def evidence(name):
    with np.load(WORK/('whole_rasters_'+name+'.npz')) as raster,np.load(WORK/(name+'_whole.npz')) as model:
        stamp=model['pts']
        np.testing.assert_array_equal(stamp,raster['pts'])
        score=np.zeros(len(stamp))
        def image_cost(key,missing,weight):
            error=raster[key].copy()
            error[raster[missing]>0]=36.
            return weight*bounded(error,16.).sum(1)
        score+=image_cost('new_boot90','new_boot_missing_points',1.)
        score+=image_cost('arc90','missing_shoe_points',.5)
        score+=image_cost('steel90','missing_steel_points',1.4)
        score+=bounded(model['source_associated_ankles'],12.).sum(1)*.32
        score+=bounded(model['joint_error'][:,11:15],12.).sum(1)*.23
        score+=35*np.nan_to_num(1-raster['full_iou'])
        with np.load(WORK/name/'modes.npz') as m:
            score+=np.sum(np.where(m['conditional_foot'],bounded(abs(model['clear_cm']),.8),0),axis=1)*4
    return score,stamp


def weights():
    old,pts=evidence('visible_motion');new,p=evidence('optical_skates')
    np.testing.assert_array_equal(p,pts)
    source=pts/12800
    with np.load(OBS/'shoe_occlusion_source.npz') as z:shots=z['shot_ids']
    # A switch penalty is measured in the same pixel loss as both image proposals.
    # Diminishing marginal loss prevents a single drifting automatic boundary from
    # replacing a well-supported whole-body interval.
    difference=np.clip(new-old,-30,30)
    state=np.zeros(len(pts),bool);soft=np.zeros(len(pts))
    for shot in np.unique(shots):
        ii=np.flatnonzero(shots==shot);w=difference[ii];n=len(w)
        penalties=np.array([[0.,4.],[4.,0.]])
        back=np.zeros((n,2),int);cost=np.zeros(2)
        for j in range(n):
            v=cost[:,None]+penalties;back[j]=v.argmin(0);cost=v.min(0)+np.array([0,w[j]+.5])
        k=int(np.argmin(cost))
        for j in range(n-1,-1,-1):
            state[ii[j]]=k;k=back[j,k]
        soft[ii]=gaussian_filter1d(state[ii].astype(float),.83,mode='nearest')
    # Keep the independently registered opening, and avoid blending across edits.
    soft[source<=23.98]=0
    cuts=np.flatnonzero(shots[:-1]!=shots[1:])
    for i in cuts:soft[max(0,i-1):i+3]=0
    dest=ROOT/'whole_image_selection.npz'
    np.savez_compressed(dest,pts=pts,base_loss=old,proposal_loss=new,selected=state,weight=soft)
    return dest


def run(suffix=''):
    path=ROOT/'whole_image_selection.npz'
    with np.load(path) as z:pts=z['pts'];sw=z['weight']
    first,second=[WORK/(n+suffix) for n in ('visible_motion','optical_skates')]
    dest=WORK/('source_selected'+suffix);dest.mkdir(exist_ok=True)
    ref,_,_,doc,packet=bind(prepared,first/'source.json',first/'candidate.npz')
    other,*_=bind(prepared,second/'source.json',second/'candidate.npz')
    a,b=ref.absolute_curve,other.absolute_curve
    np.testing.assert_array_equal(a.knots,b.knots)
    t=(pts-pts[0])/12800
    B=a.basis_sparse(t);support=np.asarray(B.sum(0)).ravel()
    w=np.divide(B.T@sw,support,out=np.zeros_like(support),where=support>1e-10)
    # At controls with a large hypothesis discrepancy, reject geometrically remote
    # alternatives, even when segmentation offers a single nearby background edge.
    with np.load(first/'modes.npz') as m:fixed=m['conditional_foot'];excluded=m['excluded']
    rot=_log(a.rotation_controls.swapaxes(-1,-2)@b.rotation_controls)
    largest=np.linalg.norm(rot,axis=-1).max(1)
    w*=np.clip((np.deg2rad(130)-largest)/np.deg2rad(40),0.,1.)
    w[np.unique(B[(pts/12800<=23.96)|excluded].indices)]=0
    # Reject only proposed controls whose adjacent lifted edges leave the native
    # rotation chart. Valid intervals keep their measured proposal.
    old_log=a._check_log_chart()
    def lift(phi):
        angle=np.linalg.norm(phi,axis=-1)
        return np.concatenate((phi*np.divide(np.sin(angle/2),angle,out=np.full_like(angle,.5),where=angle>1e-12)[...,None],np.cos(angle/2)[...,None]),axis=-1)
    previous=lift(old_log)
    while True:
        r=a.rotation_controls@_exp(w[:,None,None]*rot)
        probe=AbsoluteMotionCurve(a.knots,a.position_controls,r,a.edge_reference_quaternion)
        bad=np.flatnonzero(np.min((lift(probe._check_log_chart())*previous).sum(-1),axis=1)<0)
        if not len(bad):break
        w[np.unique(np.r_[bad,bad+1])]*=.45
    pos=a.position_controls+w[:,None]*(b.position_controls-a.position_controls)
    ax=a.axial_rotation
    other_ax=b.axial_rotation
    axial=BoneAxialRotation(ax.chains,ax.axes,ax.controls+w[:,None,None]*(other_ax.controls-ax.controls))
    q=AbsoluteMotionCurve(a.knots,pos,r,a.edge_reference_quaternion,axial)
    q.check_continuous_edge_update(a)
    proof=dict(base=digest(first/'candidate.npz'),proposal=digest(second/'candidate.npz'),
        whole_source_selection=digest(path),method=digest(__file__),altered_controls=int((w>1e-5).sum()),controls=len(w))
    doc['source_proposal_selection']=proof;write(dest/'source.json',doc)
    prov=json.loads(str(packet['joint_source_fit_json']));prov.pop('contact',None);prov.update(mode=dest.name,source_selection=proof)
    save(dest,'candidate.npz',dict(packet)|curve_metadata(q),q,absolute_reference(ref,q),prov)
    with np.load(first/'trajectory.npz') as z:compact=dict(z)
    ids=[0,1,2,4,5,7,8]
    compact.update(position=pos,rotations=r[:,ids],candidate_sha256=digest(dest/'candidate.npz'))
    np.savez_compressed(dest/'trajectory.npz',**compact)
    shutil.copyfile(first/'modes.npz',dest/'modes.npz');shutil.copyfile(first/'continuous_contact.json',dest/'continuous_contact.json')
    print(proof,flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['select']:weights()
    else:run(*sys.argv[1:2])
