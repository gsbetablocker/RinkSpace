"""Fit common translation in visually reviewed glide intervals with unknown support foot."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy import sparse as sp

from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve, greville_times
from calibration.program_tracking.body_tracking.body_gpu_linear import CuDSS
from compare import bind, ranges
from source_joint_refit import log, save
from source_review import digest
from world_motion_refit import block_matrix, project


def run(parent, prepared, ledger, review, output):
    output.mkdir(exist_ok=True, parents=True)
    doc = json.loads(review.read_text('utf8'))
    pr = review.parents[1]
    timeline = pr / 'action_timeline_1119.json'
    source = json.loads((parent / 'source.json').read_text('utf8'))
    base_record = json.loads((pr / 'fit_v11/body_accel_1119.json').read_text('utf8'))
    if (digest(timeline) != doc['timeline_sha256'] or doc['source_sha256'] !=
            json.loads(timeline.read_text('utf8'))['source']['sha256'] or
            doc['time_base'] != [1, 12800] or digest(parent / 'candidate.npz') != doc['parent_sha256']):
        raise ValueError('Ground observations do not match the source and parent')
    ref, cam, _, _, packet = bind(prepared, parent / 'source.json', parent / 'candidate.npz')
    curve = ref.absolute_curve
    ratio = ref.binding.ratio
    scale = cam.scale * ratio
    pts = ref.p['pts']
    n = len(pts)
    t = ref.times
    core = np.zeros(n, bool)
    forbidden = np.zeros(n, bool)
    for e in doc['intervals']:
        core |= (pts >= e['first_pts']) & (pts <= e['last_pts'])
    glides = json.loads((review.parent / 'action_glides_1119.json').read_text('utf8'))
    for e in glides['intervals'] + glides['grasps']:
        forbidden |= (pts >= e['first']-512) & (pts <= e['last']+512)
    for lo, hi in [(22.12,24.02),(28.82,29.50),(48.14,51.18),(77.46,78.42),
                   (81.12,93.00),(116.90,118.92),(155.40,165.80),(171.80,185.00)]:
        forbidden |= (pts >= round(lo*12800)) & (pts <= round(hi*12800))
    cuts = np.flatnonzero(cam.shot_ids[1:] != cam.shot_ids[:-1]) + 1
    for i in cuts:
        forbidden[max(0,i-2):i+2] = True
    B = curve.basis_sparse(t).tocsr()
    B.eliminate_zeros()
    centre = greville_times(curve.knots)
    movable = np.zeros(len(centre), bool)
    for e in doc['intervals']:
        a,b = (np.array([e['first_pts'],e['last_pts']])-pts[0])/12800.
        movable |= (centre >= a-.40) & (centre <= b+.40)
    movable[B[forbidden].indices] = False
    used = np.flatnonzero(movable)
    basis = B[:,used].tocsr()
    affected = basis.getnnz(axis=1) > 0
    core &= affected
    ids = np.flatnonzero(affected)
    chain = sp.kron(basis[ids],sp.eye(3),format='csr')
    with np.load(parent/'result.npz') as z:
        h = z['skate_witness_world_mid'][:,:,2].min(1)
        body = z['COCO_world_mid']
        sole = z['skate_witness_world_mid']
        edges = z['skate_edge_world_mid'][:,:,0][:,:,[0,-1]].reshape(n,4,3)
    world = np.concatenate((body, sole, edges),axis=1)[ids]
    camera = cam.midpoint['values'][ids]
    with np.load(ledger) as obs, np.load(parent/'joint_source_measurements.npz') as proj:
        np.testing.assert_array_equal(obs['pts'],pts)
        assert str(proj['candidate']) == doc['parent_sha256']
        order = np.argsort(obs['model_joint_ids'][ids],axis=1)
        visible = np.take_along_axis(obs['use'][ids],order,1)
        target = np.take_along_axis(obs['uv'][ids],order[:,:,None],1)
        uv_before = proj['uv'][ids]
        direction = np.nan_to_num(uv_before-target)*visible[:,:,None]
        direction /= np.maximum(1.,np.linalg.norm(direction,axis=-1,keepdims=True))
    nominal = project(camera,world,scale)
    pixel_w = np.broadcast_to(np.r_[np.ones(17)*1.1,np.ones(6)*2.0][None,:,None],world.shape[:2]+(2,)).copy()
    pixel_w[:,:17] *= np.where(visible,1.,.45)[:,:,None]
    penalty = [chain*25.]
    # Integrate squared derivatives of the actual cubic correction on each knot
    # span. Native-frame differences leave inter-exposure controls unconstrained.
    subtime, quadrature = curve.derivative_quadrature()
    norm = np.sqrt(quadrature/.02)
    for degree, weight in [(1,5.),(2,2.2),(3,.045)]:
        deriv = curve.basis_sparse(subtime,degree)[:,used].multiply(norm[:,None])
        penalty.append(sp.kron(deriv,sp.eye(3),format='csr')*weight)
    prior = sp.vstack(penalty,format='csr')
    ground = sp.kron(basis[core],np.array([[0.,0.,1.]]),format='csr')
    # The residual for the lower of the two blades is exact under a common translation.
    # Allow a few millimetres for the boot model and the assumed ice plane.
    weight = 1250.
    def evaluate(x,linear):
        delta = (chain@x).reshape(-1,3)
        xyz = world+delta[:,None,:]
        uv = project(camera,xyz,scale)
        diff = uv-nominal
        gap = h[core]+ground@x
        outside = gap-np.clip(gap,-.004,.004)
        worse = np.einsum('nki,nki->nk',diff[:,:17],direction)
        residual = np.concatenate([weight*outside,(diff*pixel_w).ravel(),
                                   2.*np.maximum(worse,0.).ravel(),prior@x])
        if not linear:
            return float(residual@residual)
        local = np.stack([(project(camera,xyz+v*1.e-5,scale)-uv)*1.e5 for v in np.eye(3)],axis=-1)
        image_j = block_matrix((local*pixel_w[:,:,:,None]).reshape(len(ids),-1,3))@chain
        guarded = np.einsum('nki,nkij->nkj',direction,local[:,:17])*(worse>0)[:,:,None]
        J = sp.vstack((ground.multiply((weight*(np.abs(gap)>.004))[:,None]),
                       image_j,2.*block_matrix(guarded)@chain,prior),format='csr')
        return residual,J
    x = np.zeros(3*len(used))
    solver = CuDSS()
    log(output,'source_ground_start',intervals=len(doc['intervals']),frames=int(core.sum()),controls=len(used))
    damping = 25.
    while True:
        r,J = evaluate(x,True)
        total = float(r@r)
        H = (J.T@J + sp.eye(len(x),format='csr')*damping**2).tocsr()
        H.sort_indices()
        matrix = torch.sparse_csr_tensor(torch.as_tensor(H.indptr,dtype=torch.int32,device='cuda'),
            torch.as_tensor(H.indices,dtype=torch.int32,device='cuda'),torch.as_tensor(H.data,device='cuda'),size=H.shape)
        solved,_ = solver.solve(matrix,torch.as_tensor(-(J.T@r),device='cuda'))
        step = solved.cpu().numpy()
        for frac in (1.,.5,.25,.125,.0625,.03125):
            trial = x+frac*step
            loss = evaluate(trial,False)
            if loss < total:
                x = trial
                break
        else:
            break
        log(output,'source_ground_step',loss=loss,relative=(total-loss)/max(1.,total))
        if total-loss < 1.e-7*max(1.,total):
            break
    positions = curve.position_controls.copy()
    positions[used] += x.reshape(-1,3)/ratio
    updated = AbsoluteMotionCurve(curve.knots,positions,curve.rotation_controls,curve.edge_reference_quaternion)
    np.testing.assert_allclose((B@positions-B@curve.position_controls)[forbidden],0,atol=1e-12)
    lower = h[core]+ground@x
    log(output,'ground_native',before_cm=np.percentile(h[core]*100,[50,95,100]).tolist(),
        after_cm=np.percentile(lower*100,[50,95,100]).tolist())
    previous = json.loads(str(packet['joint_source_fit_json']))
    edits = affected.copy()
    for a,b in previous['changed_ranges_pts']:
        edits |= (pts>=a)&(pts<=b)
    intervals = [[v['first_pts'],v['last_pts']] for v in ranges(edits,pts)]
    source['action_ground_review'] = dict(path=str(review),sha256=digest(review),parent=doc['parent_sha256'])
    (output/'source.json').write_text(json.dumps(source,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    save(output,'candidate.npz',packet,updated,ref,dict(stage='source_action_ground',parent_sha256=doc['parent_sha256'],
        original_sha256=base_record['verification']['candidate_sha256'],review_sha256=digest(review),
        changed_ranges_pts=intervals,intervals=len(doc['intervals']),source_frames=int(core.sum()),
        scale=scale,unassigned_support=True))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent','prepared','ledger','review','output'):
        parser.add_argument(name,type=lambda p:Path(p).resolve())
    run(**vars(parser.parse_args()))
