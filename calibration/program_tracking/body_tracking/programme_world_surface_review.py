"""Inspect the actual player mesh, rigid boots and steel for inter-part crossings."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from rinkspace.viewer3d.data import CachedSequence,ResultCatalog,ribbon_triangles,shell_triangles
from .body_prior import SMPLX_MODEL
from .programme_anatomy import skin_assignment
from .programme_surface import edge_triangle
from .surface_broad_phase import SurfaceBroadPhase


def skin_ice_review(reg, path):
    """Measure posed skin heights on the registered rink plane at every source exposure."""
    from .action_clip_input import _sha256
    detail = path.with_suffix('')
    catalog = ResultCatalog(reg.parents[4], config=detail/'player'/'viewer3d.json')
    seq = CachedSequence.from_variant(catalog, catalog.variants[0])
    digest = _sha256(path)
    with np.load(path) as data:
        source = str(data['source_sha256'])
        np.testing.assert_array_equal(data['pts'], catalog.pts)
        seconds = catalog.pts * data['time_base'][0] / data['time_base'][1]
    if seq.meta['variant']['parameter_sha256'] != digest:
        raise ValueError('Posed skin belongs to another trajectory')
    with np.load(SMPLX_MODEL) as model:
        bones = skin_assignment(SimpleNamespace(weights=model['weights']))
    groups = dict(head=[15], trunk=[0,3,6,9,12,13,14], left_leg=[1,4], right_leg=[2,5],
                  left_foot=[7,10], right_foot=[8,11], left_arm=[16,18], right_arm=[17,19],
                  left_hand=[20], right_hand=[21])
    summary = {}
    for name, joints in groups.items():
        ids = np.flatnonzero(np.isin(bones, joints))
        z = np.concatenate([seq.vertices[i:i+64,:,2][:,ids].min(1) for i in range(0,len(seconds),64)])
        below = np.flatnonzero(z < -.01)
        spans = np.split(below, np.flatnonzero(np.diff(below)>1)+1) if len(below) else []
        summary[name] = dict(minimum_m=float(z.min()), worst_source_s=float(seconds[z.argmin()]),
                             below_1cm=len(below), intervals=[[float(seconds[s[0]]), float(seconds[s[-1]]),
                                                                 float(z[s].min())] for s in spans])
    report = dict(source_sha256=source, parameter_sha256=digest, frames=len(seconds), groups=summary)
    (detail/'whole_skin_ice_review.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report


def geometry_hashes(vertices,gear):
    """Bind every native exposure to the actual cached skin and rigid equipment."""
    hashes=np.empty((len(vertices),32),dtype=np.uint8)
    for i,(body,boots) in enumerate(zip(vertices,gear,strict=True)):
        digest=hashlib.sha256(np.ascontiguousarray(body).view(np.uint8))
        digest.update(np.ascontiguousarray(boots).view(np.uint8))
        hashes[i]=np.frombuffer(digest.digest(),dtype=np.uint8)
    return hashes


def mesh_scanner(faces,nv):
    a,b=np.vstack((faces[:,0:2],faces[:,1:],faces[:,[2,0]])).T
    adj=csr_matrix((np.ones(2*len(a),bool),(np.r_[a,b],np.r_[b,a])),shape=(nv,nv))
    topology=adj+adj@adj;topology.setdiag(True)
    broad=SurfaceBroadPhase.optional(faces,topology)
    if broad is None:raise RuntimeError('Installed native surface scanner required for full programme')
    allowed=np.eye(14,dtype=bool)
    for a,b in [(0,1),(0,2),(0,5),(0,6),(0,7),(1,3),(2,4),(6,8),(7,9),
                (1,10),(2,11),(3,10),(4,11),(3,12),(4,13),(10,12),(11,13)]:
        allowed[a,b]=allowed[b,a]=True
    return broad,allowed,np.empty((3*len(faces),2),np.int32)


def crossing_faces(vertices,faces,parts,scanner,*,distal=None):
    broad,allowed,buf=scanner
    vertices=np.ascontiguousarray(vertices,np.float64)
    def fill(array):
        return broad.pairs(vertices,len(vertices),broad.faces,len(faces),broad.rows,broad.excluded,len(broad.excluded),array,len(array))
    n=fill(buf)
    if n>len(buf):
        buf=np.empty((n,2),np.int32);n=fill(buf)
    if n<0 or n>len(buf):raise ValueError('Incomplete surface broad phase')
    a,b=buf[:n].T
    active = ~allowed[parts[a],parts[b]]
    if distal is not None:
        # The arm-to-clavicle seam is continuous, but an elbow passing
        # through the torso is a real crossing away from that seam.
        active |= (distal[a] & (parts[b]==0)) | (distal[b] & (parts[a]==0))
    pairs=buf[:n][active]
    if not len(pairs):return pairs
    A,B=(vertices[faces[idx]] for idx in pairs.T)
    hits=np.zeros(len(pairs),bool)
    for X,Y in ((A,B),(B,A)):
        for v in range(3):
            hits|=edge_triangle(X[:,v],X[:,(v+1)%3],Y)[0]
    return pairs[hits]


def scan(reg,out,path,stride=1,*,reference=None):
    directory=path.with_suffix('')
    catalog=ResultCatalog(reg.parents[4],config=directory/'player'/'viewer3d.json')
    view=CachedSequence.from_variant(catalog,catalog.variants[0])
    gear=view.state['gear'];feet=gear.shape[2]
    with np.load(SMPLX_MODEL) as z:
        body_faces=z['f'].astype(int)
        raw=skin_assignment(SimpleNamespace(weights=z['weights']))
    # Left/right distinction is preserved. The torso, head and two hands have
    # their own groups. Own foot inside boot and adjacent joint seams are expected.
    group=np.array([0,1,2,0,1,2,0,3,4,0,3,4,0,0,0,5,6,7,6,7,8,9])
    labels=group[raw]
    parts=np.argmax(np.eye(14,dtype=np.int16)[labels[body_faces]].sum(1),axis=1).tolist()
    faces=[body_faces];nbody=view.vertices.shape[1]
    for foot in (0,1):
        base=nbody+feet*foot
        shell=shell_triangles(gear[0,foot,:14]);rail=ribbon_triangles((feet-14)//2)
        faces.extend((base+shell,base+14+rail))
        parts.extend([10+foot]*len(shell)+[12+foot]*len(rail))
    faces=np.concatenate(faces);parts=np.asarray(parts);nv=nbody+2*feet
    scanner=mesh_scanner(faces,nv)
    allowed=scanner[1]
    topology_hash=hashlib.sha256(faces.tobytes()+parts.tobytes()+allowed.tobytes()).hexdigest()
    fingerprints=geometry_hashes(view.vertices,gear)
    ids=np.arange(0,len(catalog.pts),stride);counts=np.zeros((len(ids),14,14),np.int32)
    intersecting=[];exposures=[]
    reuse=np.zeros(len(catalog.pts),bool);reference_sha=''
    if reference is not None:
        from .action_clip_input import _sha256
        ref=ResultCatalog(reg.parents[4],config=reference.with_suffix('')/'player/viewer3d.json')
        reference_sha=_sha256(reference)
        if ref.variants[0]['parameter_sha256']!=reference_sha:raise ValueError('Different reference mesh')
        np.testing.assert_array_equal(catalog.pts,ref.pts)
        with np.load(reference.with_suffix('')/f'surface_crossings_{stride}.npz') as z:
            np.testing.assert_array_equal(catalog.pts[ids],z['pts'])
            if str(z['parameter_sha256'])!=reference_sha:raise ValueError('Unbound previous surface scan')
            prior_hits,prior_faces,prior_counts=z['hit_frame'],z['hit_faces'],z['counts']
            prior_geometry=z.get('geometry_sha256')
            compatible=str(z.get('topology_sha256',topology_hash))==topology_hash
        with np.load(reference) as x,np.load(path) as y:
            qa=x['local_quaternion'];qb=y['local_quaternion']
            same_pose=np.min(np.abs(np.sum(qa*qb,axis=2)),axis=1)>1.-2e-14
            same_pose&=(x['pelvis_world_m']==y['pelvis_world_m']).all(axis=1)
        if compatible:
            if prior_geometry is None:
                old=CachedSequence.from_variant(ref,ref.variants[0])
                prior_geometry=geometry_hashes(old.vertices,old.state['gear'])
            if prior_geometry.shape!=fingerprints.shape:raise ValueError('Different geometry clock')
            reuse=same_pose&(fingerprints==prior_geometry).all(1)
    for k,i in enumerate(ids):
        if reuse[i]:
            counts[k]=prior_counts[k];lo,hi=np.searchsorted(prior_hits,[i,i+1])
            if hi>lo:
                intersecting.append(prior_faces[lo:hi]);exposures.extend([i]*int(hi-lo))
            continue
        vertices=np.ascontiguousarray(np.vstack((view.vertices[i],gear[i].reshape(-1,3))),np.float64)
        pairs=crossing_faces(vertices,faces,parts,scanner)
        if not len(pairs):continue
        a,b=pairs.T
        left=np.minimum(parts[a],parts[b])
        right=np.maximum(parts[a],parts[b])
        np.add.at(counts[k],(left,right),1)
        intersecting.append(pairs)
        exposures.extend([i]*len(pairs))
    names=['torso','left_leg','right_leg','left_foot','right_foot','head','left_arm','right_arm',
           'left_hand','right_hand','left_boot','right_boot','left_steel','right_steel']
    np.savez_compressed(directory/('surface_crossings_'+str(stride)+'.npz'),pts=catalog.pts[ids],counts=counts,
                        hit_frame=np.asarray(exposures,np.int32),
                        hit_faces=np.vstack(intersecting) if intersecting else np.empty((0,2),np.int32),
                        parts=names,parameter_sha256=catalog.variants[0]['parameter_sha256'],
                        identical_frames=reuse,reference_sha256=reference_sha,
                        geometry_sha256=fingerprints,topology_sha256=topology_hash)
    total=counts.sum((1,2));last=counts.sum(0)
    print(path.stem,len(ids),'with any sampled crossing',int((total>0).sum()),
          'most crossed part pairs',[(names[a],names[b],int(last[a,b])) for a,b in
                                        zip(*np.unravel_index(np.argsort(last.ravel())[-8:][::-1],last.shape))],flush=True)

def exposure_topology(packet):
    """Use the identical full-resolution rigid solids as the layered player."""
    with np.load(SMPLX_MODEL) as z:
        body = z['f'].astype(int)
        raw = skin_assignment(SimpleNamespace(weights=z['weights']))
    group = np.array([0,1,2,0,1,2,0,3,4,0,3,4,0,0,0,5,6,7,6,7,8,9])
    labels = group[raw]
    parts = np.argmax(np.eye(14,dtype=np.int16)[labels[body]].sum(1),axis=1)
    shoe = np.asarray(packet['skate_mesh_faces'],int)
    steel = np.isin(packet['skate_mesh_parts'],['steel_runner','toe_pick_head'])
    n = packet['skate_mesh_local_m'].shape[1]
    faces = np.vstack([body,len(raw)+shoe,len(raw)+n+shoe])
    parts = np.r_[parts,10+2*steel,11+2*steel]
    names = ['torso','left_leg','right_leg','left_foot','right_foot','head','left_arm','right_arm',
             'left_hand','right_hand','left_boot','right_boot','left_steel','right_steel']
    return faces,parts,labels,names


def distal_arm_faces(packet,faces):
    """Exclude the continuous shoulder seam, not the forearms next to the trunk."""
    with np.load(SMPLX_MODEL) as model:
        bones = skin_assignment(SimpleNamespace(weights=model['weights']))
        rest = model['v_template']+model['shapedirs'][:,:,:10]@packet['betas']
    free = np.isin(bones,[18,19])
    for shoulder in (16,17):
        arm = packet['rest'][shoulder+2]-packet['rest'][shoulder]
        along = (rest-packet['rest'][shoulder])@arm / (arm@arm)
        free |= (bones==shoulder)&(along>.42)
    use = faces.max(1)<len(free)
    out = np.zeros(len(faces),bool)
    out[use] = free[faces[use]].sum(1)>=2
    return out


def interval_ticks(packet, ids, fraction):
    """Sample each requested interval on its actual clock, including cuts."""
    t = packet['motion_state_ns']
    if not (0. <= fraction < 1.) or (ids<0).any() or (ids>=len(t)-int(fraction>0)).any():
        raise ValueError('Invalid interval samples')
    if fraction == 0:
        return t[ids]
    return t[ids]+np.rint((t[ids+1]-t[ids])*fraction).astype(np.int64)


def exposure_surface_check(track, packet, vertices, *, indices=None, parameter_sha256='', fraction=0.):
    """Scan native exposures for actual face intersections and skin height.

    Index results by motion states and keep their source keys. Body/skin
    clipping is reported separately from rigid segment or blade contact.
    The lining region is allowed to enter its own shoe, never the other.
    """
    from .exposure_body_fit import primary
    from .programme_world_motion import ProgrammeMotion
    motion = ProgrammeMotion.from_exposures(track,packet)
    n_clock = len(motion.times)-int(fraction>0)
    if indices is None:
        indices = np.arange(n_clock)
    indices = np.asarray(indices,dtype=int)
    ticks = interval_ticks(packet,indices,fraction)
    states = motion(ticks/1.e9)
    from .programme_skate_assembly import exposed_boot_vertices
    gear = states['joints'][:,7:9,None]+exposed_boot_vertices(packet,indices+fraction if fraction else indices) @ (
            states['rotations'][:,7:9].transpose(0,1,3,2))
    faces,parts,labels,names = exposure_topology(packet)
    expected = len(labels)+2*gear.shape[2]
    if vertices.shape!=(n_clock,len(labels),3):
        raise ValueError('Unmatched surface cache')
    scanner = mesh_scanner(faces,expected)
    distal = distal_arm_faces(packet,faces)&np.isin(parts,[6,7])
    topology_hash = hashlib.sha256(faces.tobytes()+parts.tobytes()+scanner[1].tobytes()+distal.tobytes()).hexdigest()
    n = len(indices)
    count = np.zeros((n,14,14),dtype=np.int32)
    floors = np.empty((n,10),dtype=float)
    surface_parts = [np.flatnonzero(labels==i) for i in range(10)]
    hits = []
    hashes = np.empty((n,32),dtype=np.uint8)
    for k,i in enumerate(indices):
        skin = vertices[i]
        hashes[k] = geometry_hashes(skin[None],gear[k:k+1])[0]
        mixed = np.vstack([skin,gear[k].reshape(-1,3)])
        floors[k] = [np.min(skin[j,2]) for j in surface_parts]
        pairs = crossing_faces(mixed,faces,parts,scanner,distal=distal)
        if len(pairs):
            a,c = np.sort(parts[pairs],axis=1).T
            np.add.at(count[k],(a,c),1)
            hits.append(np.c_[np.full(len(a),i,dtype=int),pairs])
    h = np.vstack(hits) if hits else np.empty((0,3),dtype=int)
    rows = primary(track)[indices]
    return dict(pts=track.pts[rows],frame=track.frame[rows],shot=track.shot[rows],
                state=indices,motion_ns=ticks,interval_fraction=np.asarray(fraction),counts=count,
                hit_frame=h[:,0],hit_faces=h[:,1:],skin_floor=floors,parts=names,
                parameter_sha256=parameter_sha256,camera_sha256=packet['camera_sha256'],
                geometry_sha256=hashes,topology_sha256=topology_hash)

