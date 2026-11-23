"""Compare the published jump, mesh and skate geometry on the original clock."""
import json
from pathlib import Path

import numpy as np

from body_rotation_refit import OUT, PARENT, OLD, UPPER, degrees
from joint_validation import JUMPS
from query_single_motion import ProgrammeMotion
from runner_image_review import digest, write


def heading(joints, left, right):
    delta=joints[:,left]-joints[:,right]
    return np.unwrap(np.arctan2(delta[:,1],delta[:,0]))/(2*np.pi)


def pose_stats(joints, rotations, mask):
    j=joints[mask]
    r=rotations[mask][:,UPPER-1]
    local_step=r[:-1].swapaxes(-1,-2)@r[1:]
    angle=np.rad2deg(np.arccos(np.clip((np.trace(local_step,axis1=-2,axis2=-1)-1)/2,-1,1)))
    hip=heading(j,1,2);shoulder=heading(j,16,17)
    return dict(hip_net_turns=float(hip[-1]-hip[0]),shoulder_net_turns=float(shoulder[-1]-shoulder[0]),
        shoulder_heading_span_turns=float(np.ptp(shoulder)),largest_relative_joint_step_deg=float(angle.max()),
        largest_angle_between_hip_and_shoulder_axes_deg=float(degrees(j[:,16]-j[:,17],j[:,1]-j[:,2]).max()))


def verify():
    key=digest(OUT/'candidate.npz')
    parent=digest(PARENT/'candidate.npz')
    model=ProgrammeMotion(OUT)
    clock=model.pts/12800.
    cases={label:dict(source_seconds=[a,b]) for label,a,b in JUMPS}
    sample_times=np.r_[[np.round((a+b)/2+.003,3) for _,a,b in JUMPS],47.243,52.56,138.924,161.08]
    with np.load(OUT/'result.npz') as new,np.load(PARENT/'result.npz') as old:
        for field in ('source_pts','skate_R_world_mid','skate_origin_world_mid','skate_lower_world_mid',
                      'skate_upper_world_mid','skate_edge_world_mid','Q_world_mid','P_world_mid'):
            np.testing.assert_array_equal(new[field],old[field],err_msg=field)
        assert str(new['transfer_parameter_sha256'])==key
        native=new['native22_world_mid']
        for label,folder in [('earlier',OLD),('before',PARENT),('after',OUT)]:
            with np.load(folder/'result.npz') as packet:
                np.testing.assert_array_equal(packet['source_pts'],model.pts)
                joints=packet['native22_world_mid'];rot=packet['local_R_mid']
                for name,a,b in JUMPS:
                    cases[name][label]=pose_stats(joints,rot,(clock>=a)&(clock<=b))
        t=np.array([abs(clock-u).argmin() for u in sample_times])
        q=model(clock[t],surface=True)
        np.testing.assert_allclose(q['native22_m'],native[t],rtol=0,atol=1.e-9)
        np.testing.assert_allclose(q['body_local_rotation'],new['local_R_mid'][t],rtol=0,atol=1.e-9)
    # The movie reads these exact material coordinates, clock and drawing scale.
    # Retain the already verified movies when their inputs are bit-identical.
    with np.load(PARENT/'blade_paths.npz') as prior,np.load(OUT/'blade_paths.npz') as now:
        for field in ('current','current_line','source_seconds','support','shot'):
            np.testing.assert_array_equal(prior[field],now[field],err_msg=field)
        assert str(now['current_sha256'])==key and str(prior['current_sha256'])==parent
    movies=json.loads((PARENT/'blade_movies.json').read_text('utf8'))
    for movie in movies.values():
        assert digest(Path(movie['path']))==movie['sha256'] and movie['candidate']==parent
        movie.update(candidate=key,identical_material_trajectory_sha256=parent)
    write(OUT/'blade_movies.json',movies)
    before=ProgrammeMotion(PARENT)(sample_times)
    after=model(sample_times)
    for field in ('blade_centerline_m','shoe_lower_m','shoe_upper_m','shoe_nodes_m','boot_rotation'):
        np.testing.assert_array_equal(before[field],after[field])
    with np.load(OUT/'body_projection_review.npz') as z, np.load(PARENT.parent/'visible_programme/wholebody133.npz') as observations:
        np.testing.assert_array_equal(model.pts,z['pts'])
        source=observations['raw'][:,:11]
        for label,a,b in JUMPS:
            valid=(clock>=a)&(clock<=b)
            for side,k in [('before','previous'),('after','current')]:
                delta=np.linalg.norm(z[k][valid,5:11]-source[valid,5:11,:2],axis=-1)
                use=np.isfinite(delta)&(source[valid,5:11,2]>=2)
                if np.any(use):
                    cases[label][side]['source_detector_arm_error_px_p50_p95']=np.percentile(delta[use],[50,95]).tolist()
    review=dict(candidate_sha256=key,parent_sha256=parent,frames=len(clock),source_seconds=clock[[0,-1]].tolist(),
        scope=json.loads((OUT/'fit_summary.json').read_text('utf8'))['body_rotation_refit']['intervals'],
        jumps=cases,source_pixel_role='Repeated single-camera detector observations. Not 3D ground truth.',
        gear_check='Exact equality of exported rigid skates and blade material positions across all source exposures, plus explicit continuous-surface probes.',
        subframe_source_seconds=sample_times.tolist())
    write(OUT/'body_rotation_review.json',review)
    print(json.dumps(cases,ensure_ascii=False),flush=True)


def verify_player_mesh():
    from rinkspace.viewer3d.data import ResultCatalog
    catalog=ResultCatalog(config=OUT/'viewer3d.json')
    folder,_=catalog.cache_path(catalog.config['default_variant'])
    meta=json.loads((folder/'metadata.json').read_text('utf8'))
    model=ProgrammeMotion(OUT)
    seconds=[48.28,48.44,48.60,49.80,77.96,117.54,163.06,175.80]
    rows=np.searchsorted(model.pts,np.rint(np.array(seconds)*12800).astype(int))
    clock=model.pts[rows]/12800.
    assert Path(meta['source_result']).resolve()==(OUT/'result.npz').resolve()
    candidate=digest(OUT/'candidate.npz')
    assert meta['variant']['parameter_sha256']==candidate
    result=digest(OUT/'result.npz')
    assert result==meta['variant']['result_sha256']
    vertices=np.load(folder/'vertices.npy',mmap_mode='r')
    assert len(vertices)==len(model.pts)==meta['frames']
    actual=model(clock,surface=True)
    error=float(np.max(np.abs(actual['body_vertices_m']-vertices[rows])))
    np.testing.assert_allclose(actual['body_vertices_m'],vertices[rows],rtol=0,atol=3.e-5)
    write(OUT/'player_mesh_check.json',dict(model=candidate,result=result,cache=str(folder),
        frames=len(vertices),vertices_per_frame=vertices.shape[1],sample_seconds=clock.tolist(),
        max_sampled_vertex_difference_m=error))


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--player-mesh',action='store_true',help='Compare a prepared native player cache to the continuous model')
    if cli.parse_args().player_mesh:verify_player_mesh()
    else:verify()

