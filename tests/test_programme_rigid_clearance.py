import numpy as np
from scipy.spatial.transform import Rotation

from calibration.program_tracking.body_tracking import programme_boot_ground as ground
from calibration.program_tracking.body_tracking.programme_world_player import equipment


def test_absolute_clearance_uses_the_rendered_sides_not_just_three_nodes():
    # Turn the shoe on its side: both named ends and the middle are above ice,
    # while the finite-width rail actually crosses it.
    mount=np.tile(np.array([[0,.11,0],[0,.075,.16],[0,.07,-.12],
                            [0,0,-.13],[0,0,0],[0,0,.15]]),(2,1,1))
    p={'mount_local_m':mount}
    # The named centreline has zero Z offset but the side edge does not.
    R=np.broadcast_to(Rotation.from_euler('y',90,degrees=True).as_matrix() @
                      Rotation.from_euler('x',90,degrees=True).as_matrix(),(1,2,3,3)).copy()
    ankle=np.zeros((1,2,3));ankle[:,:,2]=.0001
    full=ankle[:,:,None]+np.einsum('nfij,fvj->nfvi',R,equipment(p))
    nodes=ankle[:,:,None]+np.einsum('nfij,fvj->nfvi',R,mount[:,3:])
    assert nodes[...,2].min()>0 and full[:,:,14:,2].min()<0
    assert hasattr(ground,'rendered_clearance_points'), 'whole rendered geometry needs a reusable ground constraint'
    shell,steel=ground.rendered_clearance_points(p)
    for pts,expected in [(shell,full[:,:,:14,2].min(2)),(steel,full[:,:,14:,2].min(2))]:
        actual=(ankle[:,:,None]+np.einsum('nfij,fvj->nfvi',R,pts))[...,2].min(2)
        np.testing.assert_allclose(actual,expected,atol=1e-12)


def test_control_scope_leaves_hermite_halo_untouched_and_never_uses_check_pixels():
    import importlib.util
    name='calibration.program_tracking.body_tracking.programme_rigid_clearance'
    assert importlib.util.find_spec(name), 'missing reusable trial selection'
    from calibration.program_tracking.body_tracking.programme_rigid_clearance import trial_inputs
    pts=500+np.arange(15)*10
    p=dict(pts=pts,time_base=[1,100],source_sha256='film',camera_sha256='cam')
    events=dict(source_sha256='film',time_base=[1,100],spin_holds=[],flights=[])
    rows=dict(source_sha256='film',camera_sha256='cam',time_base=[1,100],steel=[
        dict(pts=560,side=0,uv=[5,10],role='fit'),dict(pts=580,side=1,uv=[8,15],role='check')])
    cfg=trial_inputs(p,events,rows,(5.2,6.1))
    np.testing.assert_array_equal(np.flatnonzero(cfg['allowed']),np.arange(4,10))
    assert [(f,s) for f,s,_ in cfg['film']]==[(6,0)]
    assert not cfg['planted'][:,1].any()
    assert not cfg['planted'][8,0]  # do not spread an isolated contact over unread times
