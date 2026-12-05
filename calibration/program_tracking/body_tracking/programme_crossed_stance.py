"""Reconcile crossed limbs with a previously verified mesh while keeping planted steel heights."""
import json
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.spatial.transform import Rotation
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_mass_height import synchronize_native_root
from .programme_held_pose import place_leg,blend_rotation,ease
from .programme_seed import log,write_packet
from .programme_world_motion import ProgrammeMotion,quat_matrices,evaluate_fk
from .programme_world_player import equipment


def section_readings(reads):
    doc=json.loads(reads.read_text(encoding='utf8'))
    if 'outline_parent_file' in doc:
        parent=reads.with_name(doc['outline_parent_file'])
        if _sha256(parent)!=doc['outline_parent_sha256']:raise ValueError('Changed jumping leg sections')
        original=json.loads(parent.read_text(encoding='utf8'))
        if any(original[k]!=doc[k] for k in ('source_sha256','camera_sha256','time_base','jump','shot','range')):
            raise ValueError('Different original for the boot openings and legs')
        for row,previous in zip(doc['rows'],original['rows'],strict=True):
            if row['pts']!=previous['pts'] or row['role']!=previous['role']:
                raise ValueError('Boot and skin readings use different exposures')
            row.update(previous)
    return doc


def _filmed_sections(reg,path,reads):
    from .programme_world_fit import calibration
    rec,pts,_,cam=calibration(reg);motion=ProgrammeMotion(path);p=motion.packet
    doc=section_readings(reads)
    if 'previous_source_file' in doc:
        earlier=reads.with_name(doc['previous_source_file'])
        if _sha256(earlier)!=doc['previous_source_sha256']:raise ValueError('Changed earlier shaft measurements')
        original=json.loads(earlier.read_text(encoding='utf8'))
        if original['source_sha256']!=doc['source_sha256'] or original['time_base']!=doc['time_base']:
            raise ValueError('Different source or clock across the cut')
        doc['rows']=sorted([*doc['rows'],*(dict(r,shot=original['shot']) for r in original['rows'])],key=lambda r:r['pts'])
    if rec['source']['sha256']!=doc['source_sha256'] or str(p['source_sha256'])!=doc['source_sha256'] or str(p['camera_sha256'])!=rec['camera']['sha256']:
        raise ValueError('Different film or camera for the crossing legs')
    np.testing.assert_array_equal(pts,p['pts']);np.testing.assert_array_equal(doc['time_base'],p['time_base'])
    ticks=[r['pts'] for r in doc['rows']];ix=np.searchsorted(pts,ticks)
    np.testing.assert_array_equal(pts[ix],ticks)
    if not np.array_equal(cam.shot_ids[ix],[r.get('shot',doc.get('shot')) for r in doc['rows']]) or not np.all(np.diff(ix)>0):
        raise ValueError('Unordered or misassigned shaft measurements')
    edges,material=leg_skin(p)
    return motion,cam,doc,ix,edges,material


def leg_skin(p):
    from .body_prior import SMPLX_MODEL
    from .programme_anatomy import skin_assignment
    material=[];edges=[]
    with np.load(SMPLX_MODEL) as smpl:
        weights=smpl['weights'];part=skin_assignment(SimpleNamespace(weights=weights));all_faces=smpl['f']
        for s in (0,1):
            face=all_faces[np.isin(part[all_faces],[1+s,4+s]).sum(1)>=2]
            ids=np.unique(face);tri=np.searchsorted(ids,face)
            edges.append(np.unique(np.sort(np.vstack((tri[:,[0,1]],tri[:,[0,2]],tri[:,[1,2]])),1),axis=0))
            material.append((smpl['v_template'][ids]+smpl['shapedirs'][ids,:,:10]@p['betas'],weights[ids],
                             smpl['posedirs'][ids].reshape(-1,486).T.copy(),len(ids),[]))
    return edges,material


def _sections(screen,edges,heights):
    """Horizontal intersections of the projected skin triangles, including foreshortened shins."""
    a=screen[:,edges[:,0]];d=screen[:,edges[:,1]]-a;out=[]
    for y in heights:
        u=np.divide(y-a[:,:,1],d[:,:,1],out=np.full_like(d[:,:,1],-1.),where=abs(d[:,:,1])>1.e-8)
        hit=(u>=0)&(u<=1)
        x=a[:,:,0]+u*d[:,:,0];z=a[:,:,2]+u*d[:,:,2]
        low=np.min(np.where(hit,x,np.inf),axis=1);high=np.max(np.where(hit,x,-np.inf),axis=1)
        near=np.min(np.where(hit,z,np.inf),axis=1);far=np.max(np.where(hit,z,-np.inf),axis=1)
        # A lifted leg can lie entirely above a lower scan line.
        depth=(np.where(hit.any(1),near,0.)+np.where(hit.any(1),far,0.))*.5
        out.append(np.column_stack((low,high,depth)))
    return np.stack(out,axis=1)


def review_sections(reg,path,reads,*,filename='filmed_leg_sections_review.json'):
    from .programme_ice_brush import surface
    from .programme_motion_overlay import camera_nodes,optical
    from .programme_world_player import dump
    motion,cam,doc,ix,edges,materials=_filmed_sections(reg,path,reads)
    p=motion.packet;t=motion.times[ix];shutter=cam.readout_times(ix);scale=cam.info['metres_per_scene_unit']
    cameras=camera_nodes(cam);screens=[]
    collars=None
    if any('collar_pixels' in row for row in doc['rows']):
        from .programme_motion_overlay import project_material
        collars=project_material(cam,motion,ix,lambda s:s['skates'][:,:,0])[:,:,:2]
    for material in materials:
        samples=[]
        for cut,c in zip((-.5,0,.5),cameras):
            xyz=surface(motion(t+cut*shutter),p,material)
            depth=np.einsum('ni,nvi->nv',c['rotation'][ix,2],xyz-c['centre'][ix,None]*scale)
            samples.append(np.dstack((optical(xyz,c,ix,scale),depth)))
        a,m,b=samples;v=m
        for _ in range(3):
            row=(2*v[:,:,1:2]/1079-1).clip(-1,1)
            v=m+.5*row*(b-a)+.5*row**2*(b+a-2*m)
        screens.append(v)
    rows=[]
    for n,read in enumerate(doc['rows']):
        marks=np.array(read['sections']);mat=[_sections(screen[n:n+1],edge,marks[:,0])[0] for screen,edge in zip(screens,edges)]
        actual=np.stack((np.minimum(mat[0][:,0],mat[1][:,0]),np.maximum(mat[0][:,1],mat[1][:,1])),axis=1)
        if not np.isfinite(actual).all():raise ValueError('No projected leg at a filmed scan line')
        errors=abs(actual-marks[:,1:]);rows.append(dict(pts=read['pts'],role=read['role'],mean_edge_error_px=float(errors.mean()),
                                                        max_edge_error_px=float(errors.max()),predicted_edges_uv=actual.tolist()))
        if 'runs' in read:
            gaps=[]
            for k,runs in enumerate(read['runs']):
                left,right=sorted((v[k,:2] for v in mat),key=lambda v:v[0])
                if not np.isfinite([*left,*right]).all():
                    predicted=0.
                else:predicted=max(0.,right[0]-left[1])
                measured=runs[1][0]-runs[0][1] if len(runs)==2 else 0.
                gaps.append(dict(y=float(marks[k,0]),source_gap_px=measured,predicted_gap_px=float(predicted)))
            rows[-1]['gaps']=gaps
        if 'collar_pixels' in read:
            marks=np.array(read['collar_pixels']);pred=collars[n]
            dist=np.linalg.norm(pred[:,None]-marks[None],axis=2)
            if len(marks)==1:errors=[dist.min()]
            else:errors=min((np.diag(dist),np.diag(dist[::-1])),key=lambda v:v@v)
            rows[-1]['collar_error_px']=np.asarray(errors).tolist()
    result=dict(parameter_sha256=_sha256(path),source_sha256=doc['source_sha256'],camera_sha256=str(p['camera_sha256']),
                source_readings=reads.name,reads_sha256=_sha256(reads),rows=rows)
    if filename is not None:
        dest=path.with_suffix('');dest.mkdir(exist_ok=True);dump(dest/filename,result)
    return result


def fit_sections(reg,out,path,reads,version):
    from scipy.interpolate import PchipInterpolator
    from .programme_ice_brush import surface
    from .programme_motion_overlay import optical
    from .programme_world_ik import unit
    from .programme_world_motion import with_local_quaternions
    model,cam,doc,ix,edges,materials=_filmed_sections(reg,path,reads)
    p=model.packet;a,b=doc['range'];t=model.times
    rows=np.flatnonzero((t>=a-1e-8)&(t<=b+1e-8)&np.isin(cam.shot_ids,cam.shot_ids[ix]))
    if not len(rows) or not np.isin(ix,rows).all():raise ValueError('Crossing legs outside the filmed interval')
    tt=t[rows];state=model(tt);j=state['joints'];r=state['rotations'];scale=cam.info['metres_per_scene_unit']
    gain=ease((tt-a)/.065)*ease((b-tt)/.09)
    angles=np.linspace(-2.36,2.36,55);n=len(tt);count=len(angles);mid=count//2
    side_info=[];axes=[unit(j[:,7+s]-j[:,1+s]) for s in (0,1)]
    # Evaluate both knee planes independently. Each swivel preserves the
    # native hip, ankle, boot orientation and both measured bone lengths.
    for side in (0,1):
        xyz=surface(state,p,materials[side]);axis=axes[side];hip=j[:,1+side]
        turns=Rotation.from_rotvec((axis[:,None]*gain[:,None,None]*angles[None,:,None]).reshape(-1,3)).as_matrix().reshape(n,count,3,3)
        knees=hip[:,None]+(turns@(j[:,4+side]-hip)[:,None,:,None]).squeeze(-1)
        bands={}
        for read,frame in zip(doc['rows'],ix):
            if read['role']!='fit':continue
            k=frame-rows[0];index=np.full(count,frame)
            vs=hip[k]+np.einsum('lij,vj->lvi',turns[k],xyz[k]-hip[k])
            uv=optical(vs,cam.midpoint,index,scale)
            depth=(vs-cam.midpoint['centre'][frame]*scale)@cam.midpoint['rotation'][frame,2]
            marks=np.asarray(read['sections'])
            bands[k]=_sections(np.dstack((uv,depth)),edges[side],marks[:,0])
        side_info.append((knees,bands))
    selected=np.full((n,2),mid,int)
    near=('left','right').index(doc['near_leg'])
    reads_by_row={frame-rows[0]:np.asarray(q['sections']) for frame,q in zip(ix,doc['rows']) if q['role']=='fit'}
    for iteration in range(6):
        for side in (1-near,near):
            knees,bands=side_info[side];other=1-side
            cost=np.broadcast_to(.22*(angles/1.2)**2,(n,count)).copy()
            for k,marks in reads_by_row.items():
                mat=bands[k];fixed=side_info[other][1][k][selected[k,other]]
                low=np.minimum(mat[:,:,0],fixed[:,0]);high=np.maximum(mat[:,:,1],fixed[:,1])
                error=np.stack((low-marks[:,1],high-marks[:,2]),2)
                cost[k]+=4.*(np.sqrt(1+(np.nan_to_num(error,posinf=1000,neginf=-1000)/4.)**2)-1).mean((1,2))
                overlap=(np.minimum(mat[:,:,1],fixed[:,1])-np.maximum(mat[:,:,0],fixed[:,0])).clip(0)
                width=np.maximum(1.,np.minimum(mat[:,:,1]-mat[:,:,0],fixed[:,1]-fixed[:,0]))
                fraction=np.clip(overlap/width,0,1)
                gap=(mat[:,:,2]-fixed[:,2])*(1 if side!=near else -1)
                lo,hi=doc.get('occlusion_s',doc['range'])
                if lo<=tt[k]<=hi:
                    cost[k]+=3.*(fraction*(np.maximum(0,.115*fraction-gap)/.033)**2).mean(1)
            val=cost[0]+8*angles**2;back=[]
            for k in range(1,n):
                distance=np.linalg.norm(knees[k-1,:,None]-knees[k,None],axis=2)
                penalty=(np.maximum(distance-.035,0)/.026)**2
                options=val[:,None]+penalty+.5*((angles[:,None]-angles[None,:])/.34)**2
                back.append(options.argmin(0));val=cost[k]+options.min(0)
            index=int((val+8*angles**2).argmin());route=[index]
            for prev in reversed(back):index=int(prev[index]);route.append(index)
            selected[:,side]=route[::-1]
    offset=gain[:,None]*gaussian_filter1d(angles[selected],.72,axis=0,mode='nearest')
    angle_at=PchipInterpolator(tt,offset,axis=0)
    # Apply the fitted knee planes on the existing stance clock. Close the
    # body mass after each pair of inverse-kinematic steps to retain the skates.
    clock=p['stance_ik_curve_pts'];sec=clock*float(p['time_base'][0])/p['time_base'][1]
    take=(sec>tt[0])&(sec<tt[-1]);indices=np.flatnonzero(np.convolve(take.astype(int),np.ones(65,int),'same')>0)
    query=sec[indices];angle=angle_at(query.clip(tt[0],tt[-1]));angle[~take[indices]]=0
    current=model(query);raw=model.rot(query);local=quat_matrices(raw)
    j=current['joints'];r=current['rotations'];initial=local.copy();hint=j[:,[4,5]].copy()
    for side in (0,1):
        axis=unit(j[:,7+side]-j[:,1+side]);turn=Rotation.from_rotvec(axis*angle[:,side,None]).as_matrix()
        initial[:,1+side]=r[:,0].transpose(0,2,1)@turn@r[:,1+side]
        initial[:,7+side]=(turn@r[:,4+side]).transpose(0,2,1)@r[:,7+side]
        hint[:,side]=j[:,1+side]+(turn@(j[:,4+side]-j[:,1+side])[:,:,None]).squeeze(-1)
    root=j[:,0].copy()
    for _ in range(14):
        final=initial.copy()
        for s in (0,1):place_leg(p,root,final,s,j[:,7+s],r[:,7+s],hint[:,s])
        _,_,_,mass=evaluate_fk(root,final,p,p['mount_local_m'])
        root+=current['com']-mass
    bones=[1,2,4,5,7,8];old=raw[:,bones]
    quats=Rotation.from_matrix(final[:,bones].reshape(-1,3,3)).as_quat().reshape(old.shape)
    quats*=np.where((quats*old).sum(2,keepdims=True)<0,-1,1)
    native=np.flatnonzero(np.isin(clock[indices],p['pts'])&take[indices])
    q=p['local_quaternion'].copy();q[np.ix_(np.searchsorted(p['pts'],clock[indices[native]]),bones)]=quats[native]
    update=with_local_quaternions(p,q);baseline=ProgrammeMotion(update)
    desired=quats*np.linalg.norm(old,axis=2,keepdims=True);desired[~take[indices]]=old[~take[indices]]
    inc=desired-baseline.rot(query)[:,bones];native=np.isin(clock[indices],p['pts'])
    np.testing.assert_allclose(inc[native],0,rtol=0,atol=1e-8);inc[native]=0.
    np.testing.assert_allclose(inc[[0,1,-2,-1]],0,rtol=0,atol=1e-9)
    sel=np.ix_(indices,np.searchsorted(p['stance_ik_curve_joints'],bones))
    delta=update['stance_ik_curve_delta'].copy();rate=update['stance_ik_curve_rate'].copy()
    delta[sel]+=inc;rate[sel]+=np.gradient(inc,query,axis=0,edge_order=2)
    update.update(stance_ik_curve_delta=delta,stance_ik_curve_rate=rate,
                  filmed_leg_sections_sha256=_sha256(reads),filmed_leg_sections_parent_sha256=_sha256(path))
    synchronize_native_root(update);outside=~np.isin(p['pts'],clock[indices])
    for key in ('pelvis_world_m','pelvis_velocity_offset_m_s'):update[key][outside]=p[key][outside]
    dest=path.with_name(version+'.npz');write_packet(dest,**update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'filmed_crossing_legs',path=str(dest),reads_sha256=_sha256(reads),peak_swivel_rad=abs(offset).max(0).tolist())
    return dest


def fit(out,path,reference,measured,stance_file,dest):
    m=ProgrammeMotion(path);donor=ProgrammeMotion(reference);p=m.packet;t=m.times;n=len(t)
    np.testing.assert_array_equal(p['pts'],donor.packet['pts'])
    def depth(parent):
        with np.load(parent.with_suffix('')/'surface_interior.npz') as z:
            if z['parameter_sha256']!=_sha256(parent):raise ValueError('Wrong folded-limb mesh')
            v=np.zeros(n);np.maximum.at(v,z['frames'],-z['gap']);return v
    clean=depth(reference)
    hit=np.zeros(n)
    for measured_path in measured:
        actual=depth(measured_path)
        hit=np.maximum(hit,np.clip((actual-np.maximum(.016,clean+.003))/.007,0,1))
    with np.load(stance_file) as st:
        np.testing.assert_array_equal(st['pts'],p['pts'])
        scope=st['scope'];stance=st['weight']
    # Use the full, previously unpenetrated bend plane at a deep crossing.
    # Blend on either side before anchoring the loaded foot again.
    weight=gaussian_filter1d(maximum_filter1d(hit,19),2.3)
    active=np.flatnonzero(scope>.001)
    weight*=ease((t-t[active[0]])/.16)*ease((t[active[-1]]-t)/.16)
    rows=np.flatnonzero(weight>1e-6);q=p['local_quaternion'].copy()
    for group in np.array_split(rows,max(1,len(rows)//140)):
        orig=m(t[group]);current=quat_matrices(q[group])
        hint=quat_matrices(donor.packet['local_quaternion'][group])
        base=blend_rotation(current,hint,weight[group,None,None])
        root=orig['joints'][:,0].copy();j,R,g,cm=evaluate_fk(root,base,p,p['mount_local_m'])
        root+=orig['com']-cm;j,R,g,_=evaluate_fk(root,base,p,p['mount_local_m'])
        ankle=j[:,[7,8]].copy();rot=R[:,[7,8]];knee=j[:,[4,5]]
        boot=ankle[:,:,None]+np.einsum('nsij,skj->nski',rot,equipment(p)[:,:14])
        h=g[:,:,3:,2].min(2);lowest=np.minimum(h,boot[:,:,:,2].min(2))
        anchor=stance[group]
        desired=orig['skates'][:,:,3:,2].min(2)
        dz=anchor*(desired-h)
        dz=np.maximum(dz,-.00065-lowest)
        ankle[:,:,2]+=dz
        for _ in range(10):
            local=base.copy()
            for s in (0,1):place_leg(p,root,local,s,ankle[:,s],rot[:,s],knee[:,s])
            _,_,_,com=evaluate_fk(root,local,p,p['mount_local_m']);root+=orig['com']-com
        raw=Rotation.from_matrix(local.reshape(-1,3,3)).as_quat().reshape(len(group),55,4)
        q[group]=raw*np.where((q[group]*raw).sum(2)<0,-1,1)[:,:,None]
    p['local_quaternion']=q;synchronize_native_root(p);write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as data:write_packet(dest.with_name(dest.stem+'_phase.npz'),**dict(data))
    log(out,'folded_limb_reconciliation',path=str(dest),source=_sha256(path),checked_meshes=[_sha256(z) for z in measured],changed_frames=len(rows))

