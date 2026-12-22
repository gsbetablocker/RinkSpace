"""Measure supported steel and sample the saved joint trajectory between exposures."""
import numpy as np
from scipy.spatial.transform import Rotation
from runner_image_review import WORK,write,digest
from query_single_motion import ProgrammeMotion
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.skate_physics import batch_features


def proof(folder):
    model=ProgrammeMotion(folder)
    compact=BladeTrajectory(folder/'trajectory.npz')
    with np.load(folder/'modes.npz') as z:
        condition=z['conditional_foot'].copy()
        np.testing.assert_array_equal(condition,(z['decision'][:,None]&[1,2])>0)
    native=model.pts/12800
    condition[native<=23.96]=True
    # Probe halfway between successive 800 Hz leg-detail controls as well.
    hz=1600
    samples_per_frame=hz//50
    grid=np.arange(round(model.start*hz),round(model.end*hz)+1)/hz
    shell=model.ref.binding.deform(model.ref.binding.packet()['upper'],model.ref.binding.rigid_upper_shape[None])[0]
    heights=[];solid=[]
    for ii in np.array_split(np.arange(len(grid)),(len(grid)+511)//512):
        s=compact(grid[ii])
        R=s['boot_rotation'];O=s['origin_m']
        part=batch_features(model.ref.binding,R,O/compact.ratio)['height'].min(-1)
        top=O[:,:,2]+np.einsum('nfj,fvj->nfv',R[:,:,2],shell).min(-1)*compact.ratio
        heights.append(s['lowest_steel_m'][:,:,2]);solid.append(np.minimum(part,top))
    h=np.concatenate(heights);solid=np.concatenate(solid)
    k=np.arange(len(grid))//samples_per_frame;j=np.minimum(k+1,len(native)-1)
    stable=condition[k]&condition[j]
    stable[::samples_per_frame]=condition
    def extreme(arr, valid):
        size=np.where(valid,abs(arr),-1)
        i,f=np.unravel_index(size.argmax(),size.shape)
        return dict(value_m=float(arr[i,f]),seconds=float(grid[i]),foot=['left','right'][f],samples=int(valid.sum()))
    com=[];agreement=0.
    for ii in np.array_split(np.arange(len(native)),(len(native)+255)//256):
        t=native[ii]
        s=model(t,surface=False)
        com.append(s['system_com_m'])
        b=compact(t)
        agreement=max(agreement,np.abs(s['lowest_steel_m']-b['lowest_steel_m']).max(),np.abs(s['boot_origin_m']-b['origin_m']).max())
    c=np.concatenate(com);step=np.linalg.norm(np.diff(c,axis=0),axis=1)
    im=int(step.argmax());cut=int(np.searchsorted(native,144.98))
    off=grid[3::721]
    a=model(off,surface=False);b=compact(off)
    agreement=max(agreement,np.abs(a['lowest_steel_m']-b['lowest_steel_m']).max(),np.abs(a['boot_origin_m']-b['origin_m']).max())
    if agreement>1e-8:
        raise ValueError(f'Compact and full FK disagree by {agreement} m')
    at=model([model.start,(model.start+model.end)/2+.003,model.end])
    assert at['native55_m'].shape==(3,55,3) and at['shoe_nodes_m'].shape==(3,2,6,3)
    np.testing.assert_allclose(at['native55_m'][:,:22],at['native22_m'],atol=1e-10)
    dist=np.linalg.norm(at['shoe_nodes_m'][:,:,:,None]-at['shoe_nodes_m'][:,:,None,:],axis=-1)
    rigid=float(np.max(np.abs(dist-dist[:1])))
    if rigid>1.e-9:raise ValueError('Boot material distances change')
    ts=native[native<=23.96]
    old=ProgrammeMotion(WORK/'skater_motion')
    # local_R omits the root. Native ankle IDs 7 and 8 are its rows 6 and 7.
    angles=[]
    for g in (old,model):
        rr=g.ref.at(ts-model.start)['local_R'][:,[6,7]]
        mag=Rotation.from_matrix((rr[0].swapaxes(-1,-2)@rr).reshape(-1,3,3)).magnitude().reshape(-1,2)
        angles.append(np.rad2deg(mag.max(0)).tolist())
    i=extreme(np.minimum(0,solid),np.ones_like(stable))
    report=dict(candidate_sha256=digest(folder/'candidate.npz'),source_seconds=[model.start,model.end],
                frames=len(native),subframe_hz=hz,min_solid=i,stable_contact=extreme(h,stable),
                feet_full_compact_max_m=float(agreement),rigid_node_distance_variation_m=rigid,
                largest_COM_step_m=float(step[im]),largest_COM_step_seconds=native[[im,im+1]].tolist(),
                com_at_144_98_step_m=float(step[cut]),opening_ankle_local_excursion_deg=dict(previous=angles[0],current=angles[1]),
                body_vertices=int(at['body_vertices_m'].shape[1]))
    write(folder/'physical_readings.json',report)
    print(report,flush=True)


if __name__=='__main__':
    proof(WORK/'visible_parts')
