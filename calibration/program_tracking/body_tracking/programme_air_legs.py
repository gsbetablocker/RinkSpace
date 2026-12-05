"""Fit both legs and both rigid skates through a photographed jump on the native clock."""
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_pivot_motion import ease
from .programme_seed import log,write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,make_quat,quat_matrices
from scipy.spatial import ConvexHull


def observations(path):
    notes=json.loads(path.read_text(encoding='utf8'))
    if 'inherits' not in notes:return notes
    parent=path.with_name(notes['inherits']['file'])
    if _sha256(parent)!=notes['inherits']['sha256']:raise ValueError('Changed native jump observations')
    base=observations(parent)
    if base['source_sha256']!=notes['source_sha256']:raise ValueError('Jump regions use a different film')
    rows={r['pts']:r for r in base['rows']}
    for r in notes['regions']:rows[r['pts']]['lower_foot_regions']=r['lower_foot_regions']
    return base


def polygon_normals(vertices):
    polygon=np.asarray(vertices,float)
    polygon=polygon[ConvexHull(polygon).vertices]
    sides=np.roll(polygon,-1,axis=0)-polygon
    normals=np.column_stack((sides[:,1],-sides[:,0]))/np.linalg.norm(sides,axis=1)[:,None]
    return polygon,normals


def next_exposure_regions(source,pts,rows):
    """Carry visible lower-boot regions one exposure using verified image features."""
    import av
    import cv2
    stamps=set(map(int,pts));images={}
    all_polys=[np.asarray(v) for r in rows for v in r.get('lower_foot_regions',[])]
    if not all_polys:return []
    vertices=np.vstack(all_polys)
    origin=np.maximum(0,vertices.min(0)-100)
    far=vertices.max(0)+101
    with av.open(source) as cap:
        stream=cap.streams.video[0];cap.seek(int(pts[0])-1,stream=stream)
        for frame in cap.decode(stream):
            if frame.pts>pts[-1]:break
            if frame.pts in stamps:
                im=frame.to_ndarray(format='gray')
                images[frame.pts]=np.ascontiguousarray(im[origin[1]:far[1],origin[0]:far[0]])
    if set(images)!=stamps:raise ValueError('Missing native jump frames for source flow')
    out=[];lk=dict(winSize=(19,19),maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.025))
    for r in rows:
        stamp=r['pts'];i=np.searchsorted(pts,stamp);a=images[stamp]
        for k,poly in enumerate(r.get('lower_foot_regions',[])):
            poly=np.asarray(poly)-origin;mask=np.zeros_like(a)
            cv2.fillConvexPoly(mask,cv2.convexHull(poly.astype('i')),255)
            raw=cv2.goodFeaturesToTrack(a,55,.006,3.,mask=mask,blockSize=5)
            if raw is None or len(raw)<4:continue
            for h in (i-1,i+1):
                if not 0<=h<len(pts):continue
                b=images[pts[h]];fwd,ok,_=cv2.calcOpticalFlowPyrLK(a,b,raw,None,**lk)
                rev,back,_=cv2.calcOpticalFlowPyrLK(b,a,fwd,None,**lk)
                good=ok.ravel().astype(bool)&back.ravel().astype(bool)&(np.linalg.norm(rev-raw,axis=2).ravel()<1.55)
                if good.sum()<4:continue
                transform,inliers=cv2.estimateAffinePartial2D(raw[good],fwd[good],method=cv2.RANSAC,
                    ransacReprojThreshold=2.2,maxIters=200,refineIters=8)
                if transform is None or inliers.sum()<4 or inliers.mean()<.57:continue
                size=np.linalg.norm(transform[0,:2])
                if not .7<size<1.35:continue
                # Require evidence on more than one small polished glint.
                points=raw[good][inliers.ravel().astype(bool),0]
                if np.ptp(points,axis=0).max()<10:continue
                mapped=poly@transform[:,:2].T+transform[:,2]+origin
                out.append((h,i,k,len(r['lower_foot_regions']),mapped))
    return out


def ordered_targets(rows,field,ids,old,pts,time_base):
    """Resolve one consistent pair of identities through projected crossings."""
    pairs=[r for r in rows if len(r[field])==2]
    indices=np.searchsorted(pts,[r['pts'] for r in pairs])
    options=np.asarray([[r[field],r[field][::-1]] for r in pairs])
    correction=options-old[indices,None]
    cost=np.sum(correction**2,axis=(2,3))/29.**2
    for i,r in enumerate(pairs):
        if ids in r:
            cost[i,int(r[ids][0]=='left')]=1.e8
    time=pts[indices]*time_base[0]/time_base[1]
    best=cost[0];back=[]
    for i in range(1,len(indices)):
        sigma=9.+200*(time[i]-time[i-1])
        change=(correction[i-1,:,None]-correction[i,None,:])/sigma
        scores=best[:,None]+np.sum(change**2,axis=(2,3))
        back.append(scores.argmin(0));best=cost[i]+scores.min(0)
    route=[best.argmin()]
    for b in reversed(back):route.append(b[route[-1]])
    return indices,options[np.arange(len(options)),route[::-1]]


def fit(reg,out,path,reads,version,*,native_flow=False,clearance_reference=None,orientation_only=False,
        retain_depth=False):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    doc,clock,_,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    notes=observations(reads)
    if notes['source_sha256']!=doc['source']['sha256'] or notes['time_base']!=p['time_base'].tolist():
        raise ValueError('Jump observations use a different native clock')
    lo,hi=notes['range'];ii=np.flatnonzero((fn.times>=lo)&(fn.times<=hi))
    if not np.all(cam.shot_ids[ii]==notes['shot']):raise ValueError('Jump interval crosses cameras')
    pts=clock[ii];t=fn.times[ii];n=len(ii);scale=cam.info['metres_per_scene_unit']
    with np.load(path.with_suffix('')/(notes['shot']+'.npz')) as z:
        idx=np.searchsorted(z['pts'],pts);np.testing.assert_array_equal(z['pts'][idx],pts)
        joints=z['joint55_uv'][idx][:,[4,5,7,8]];gear=z['skate6_uv'][idx]
    rows=[r for r in notes['rows'] if r['role']=='fit']
    if set(r['pts'] for r in rows)&set(r['pts'] for r in notes['rows'] if r['role']=='check'):
        raise ValueError('Overlapping jump fit/check exposures')
    lower=np.einsum('nfkd,k->nfd',gear[:,:,:3],[.12,.44,.44])
    fi,foot_goal=ordered_targets(rows,'feet','foot_ids',lower,pts,p['time_base'])
    ki,knee_goal=ordered_targets(rows,'knees','knee_ids',joints[:,:2],pts,p['time_base'])
    state=fn(t);j=state['joints'];R=state['rotations'];g=state['skates']
    hip,knee,ankle=[1,2],[4,5],[7,8]
    armature=quat_matrices(p['local_quaternion'][ii])
    def T(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    mix=ease(np.minimum(t-lo,hi-t)/.10)
    if orientation_only or retain_depth:
        material=json.loads(reads.read_text(encoding='utf8'))['regions']
        stamps=[v['pts'] for v in material]
        samples=np.searchsorted(pts,[min(stamps),max(stamps)])
        mix*=ease(np.minimum(t-t[samples[0]]+.10,t[samples[1]]+.10-t)/.10)
    seed=[]
    for side,bone in enumerate(ankle):
        v=Rotation.from_matrix(armature[:,bone]).as_rotvec()
        good=np.linalg.norm(v,axis=1)<np.deg2rad(67.)
        if good.sum()<2:raise ValueError('Missing adjacent jump ankle orientations')
        guide=np.column_stack([np.interp(t,t[good],x[good]) for x in v.T])
        guide=gaussian_filter1d(guide,1.1,axis=0,mode='nearest')
        seed.append(Rotation.from_rotvec(v*(1-mix[:,None])+guide*mix[:,None]).as_matrix())
    seed=T(np.stack(seed,1) if clearance_reference is None and not (orientation_only or retain_depth)
           else armature[:,ankle]);gain=T(mix)
    leg0=T(R[:,hip]);knee0=T(armature[:,knee]);foot0=T(R[:,ankle])
    upper=T(p['rest'][knee]-p['rest'][hip]);lower_leg=T(p['rest'][ankle]-p['rest'][knee])
    old_k=T(j[:,knee]-j[:,hip]);old_a=T(j[:,ankle]-j[:,hip]);boot_lever=T(g-j[:,ankle,None])
    root_axes=T(R[:,0]);old_shin=T(R[:,knee])
    nodes=np.concatenate((j[:,knee],j[:,ankle],g.reshape(n,12,3)),axis=1)
    _,jac=cam.with_jacobian(nodes/scale,ii)
    J=T(jac/scale);uv0=T(np.concatenate((joints,gear.reshape(n,12,2)),axis=1))
    row=(uv0[:,:,1]/1079.-.5).clamp(-.5,.5)*T(cam.readout_times(ii))[:,None]
    # Every moving mass element belongs to one of these three rotations per
    # leg. Include the skate masses carried by the ankle nodes.
    mass=p['mass_fraction'];ids=p['mass_ids']
    centres=j[:,ids]+np.einsum('nsij,sj->nsi',R[:,ids],p['mass_offsets'])
    weights=[];levers=[]
    for parent,children in ((hip,[[1],[2]]),(knee,[[4],[5]]),(ankle,[[7,10],[8,11]])):
        w=[];arm=[]
        for s,group in enumerate(children):
            use=np.isin(ids,group);w.append(mass[use].sum())
            arm.append(np.einsum('nsi,s->ni',centres[:,use]-j[:,parent[s],None],mass[use]))
        weights.append(T(w)[None,:,None]);levers.append(T(np.stack(arm,1)))
    knots=np.arange(-2,n+2,1.5);basis=np.exp(-.5*((np.arange(n)[:,None]-knots)/1.)**2)
    basis=T(basis/basis.sum(1,keepdims=True));controls=torch.nn.Parameter(T(np.zeros((len(knots),14))))
    opt=torch.optim.Adam([controls],lr=.029)
    regions=[];assigned={i:u for i,u in zip(fi,foot_goal)};material_sides={}
    for r in rows:
        if 'lower_foot_regions' not in r:continue
        i=np.searchsorted(pts,r['pts']);polys=r['lower_foot_regions']
        for k,poly in enumerate(polys):
            feet=[0,1] if len(polys)==1 else [np.argmin(np.linalg.norm(assigned[i]-np.asarray(r['feet'][k]),axis=1))]
            start,normal=polygon_normals(poly);regions.append((i,feet,T(start),T(normal),2.5,1.))
            material_sides[i,k]=feet
    flow=next_exposure_regions(doc['source']['path'],pts,rows) if native_flow else []
    for h,i,k,_,mapped in flow:
        start,normal=polygon_normals(mapped)
        regions.append((h,material_sides[i,k],T(start),T(normal),6.,.50))
    foot_goal=T(foot_goal);knee_goal=T(knee_goal)
    merged=[(np.searchsorted(pts,r['pts']),T(r['feet'][0])) for r in rows if len(r['feet'])==1]
    arcs=[(np.searchsorted(pts,r['pts']),[T(a) for a in r['visible_steel']]) for r in rows if r.get('visible_steel')]
    I=torch.eye(3,device='cuda');flex=T(Rotation.from_matrix(armature[:,knee].reshape(-1,3,3)).as_rotvec().reshape(n,2,3)[:,:,0])
    # Resolve measured thigh/knee intersections using the depth ordering of the
    # pre-refit trajectory, while still fitting the visible knees, boots and rail.
    depth_prior=None
    if retain_depth:
        ray=j[:,knee+ankle]-cam.midpoint['centre'][ii,None]*scale
        ray/=np.linalg.norm(ray,axis=2,keepdims=True)
        depth_prior=T(ray),T(np.zeros((n,4))),gain
    if clearance_reference is not None:
        with np.load(path.with_suffix('')/'surface_interior.npz') as interior:
            if str(interior['parameter_sha256'])!=_sha256(path):raise ValueError('Wrong leg surface witnesses')
            part=interior['part']
            hits=(interior['gap']<-.022)&np.all(np.isin(part,[1,2,3,4,10,11,12,13]),axis=1)
            frames=np.intersect1d(ii,interior['frames'][hits])-ii[0]
        if len(frames):
            guide=ProgrammeMotion(clearance_reference)
            if guide.packet['source_sha256']!=p['source_sha256']:raise ValueError('Wrong depth reference')
            distance=np.min(abs(t[:,None]-t[frames]),axis=1)
            weight=ease(1-distance/.11)
            ray=j[:,knee+ankle]-cam.midpoint['centre'][ii,None]*scale
            ray/=np.linalg.norm(ray,axis=2,keepdims=True)
            gap=((guide(t)['joints'][:,knee+ankle]-j[:,knee+ankle])*ray).sum(2)
            depth_prior=T(ray),T(gap),T(weight)
    def pose():
        par=(basis@controls).reshape(n,2,7)*gain[:,None,None]
        if orientation_only:
            par=torch.cat((torch.zeros_like(par[:,:,:4]),par[:,:,4:]),dim=2)
        thigh=leg0@axis_angle_to_matrix(par[:,:,:3]);bend=par[:,:,3];zero=torch.zeros_like(bend)
        shin=thigh@knee0@axis_angle_to_matrix(torch.stack((bend,zero,zero),2))
        boot=shin@seed@axis_angle_to_matrix(par[:,:,4:])
        dk=(thigh@upper[None,:,:,None]).squeeze(-1)-old_k
        da=dk+old_k+(shin@lower_leg[None,:,:,None]).squeeze(-1)-old_a
        turns=[thigh@leg0.transpose(-1,-2)-I,shin@old_shin.transpose(-1,-2)-I,boot@foot0.transpose(-1,-2)-I]
        dg=da[:,:,None]+(turns[2][:,:,None]@boot_lever[:,:,:,:,None]).squeeze(-1)
        mass_shift=weights[1]*dk+weights[2]*da
        for rot,lever in zip(turns,levers):mass_shift=mass_shift+(rot@lever[:,:,:,None]).squeeze(-1)
        dp=-mass_shift.sum(1)
        dn=torch.cat((dk,da,dg.reshape(n,12,3)),1)+dp[:,None]
        vel=torch.gradient(dn,spacing=(float(np.median(np.diff(t))),),dim=(0,))[0]
        v=uv0+(J@(dn+vel*row[:,:,None])[:,:,:,None]).squeeze(-1)
        return par,thigh,shin,boot,v,dp,dn
    for epoch in range(260):
        par,thigh,shin,boot,uv,dp,dn=pose();g_uv=uv[:,4:].reshape(n,2,6,2)
        centre=.12*g_uv[:,:,0]+.44*(g_uv[:,:,1]+g_uv[:,:,2])
        def robust(d,sigma):return torch.sqrt(1+d.square().sum(-1)/sigma**2)-1
        foot_weight=10. if retain_depth else 5.
        loss=foot_weight*robust(centre[fi]-foot_goal,5.).mean()+2.7*robust(uv[ki,:2]-knee_goal,8.).mean()
        for row_i,target in merged:
            loss+=.85*robust(centre[row_i].mean(0)-target,5.)
            loss+=.24*torch.relu((centre[row_i,0]-centre[row_i,1]).norm()-20.).square()/10.**2
        line=[]
        for row_i,visible in arcs:
            rail=g_uv[row_i,:,3:];seg=rail[:,1:]-rail[:,:-1];cost=[]
            for points in visible:
                offset=points[:,None,None]-rail[None,:,:-1]
                u=((offset*seg).sum(-1)/seg.square().sum(-1).clamp_min(.04)).clamp(0,1)
                ds=(offset-u[:,:,:,None]*seg).square().sum(-1).amin(2)
                error=(torch.sqrt(1+ds/3.6**2)-1).mean(0)
                if regions:
                    direction=points[-1]-points[0];length=direction.norm()
                    normal=torch.stack((-direction[1],direction[0]))/length.clamp_min(1.)
                    tilt=(rail[:,-1]-rail[:,0])@normal
                    error+=.36*((length-8.)/26.).clamp(0,1)*(torch.sqrt(1+(tilt/6.)**2)-1)
                cost.append(error)
            if len(cost)==2:line.append(.5*torch.minimum(cost[0][0]+cost[1][1],cost[0][1]+cost[1][0]))
            else:line.extend(e.amin() for e in cost)
        if line:loss+=3.5*torch.stack(line).mean()
        if regions:
            outside=[]
            for i,feet,start,normal,padding,weight in regions:
                rail=g_uv[i,feet,3:]
                error=((rail[:,:,None]-start)*normal).sum(-1).amax(-1)
                outside.append(weight*torch.relu(error-padding).square().amax())
            region_weight=9. if orientation_only or retain_depth else 2.8
            loss+=region_weight*torch.stack(outside).sum()/sum(v[-1] for v in regions)/5.**2
        loss+=.8*dp.square().sum(1).mean()/.014**2+.18*par.square().mean()/.23**2
        rel=shin.transpose(-1,-2)@boot;cos=(rel.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2
        loss+=7*(gain[:,None]*torch.relu(.39-cos).square()).mean()
        loss+=5*torch.relu(-.035-flex-par[:,:,3]).square().mean()/.055**2
        # The rotation of the whole athlete remains in the pelvis. Remove it
        # before regularising the actual leg and skate orientations.
        for rot,sigma in ((root_axes[:,None].transpose(-1,-2)@thigh,.10),
                          (root_axes[:,None].transpose(-1,-2)@boot,.11),(rel,.085)):
            step=rot[:-1].transpose(-1,-2)@rot[1:]
            loss+=.62*(gain[1:-1,None]*torch.diff(step,dim=0).square().sum((-1,-2))).mean()/sigma**2
        loss+=.40*torch.diff(dn[:,:4],n=2,dim=0).square().sum(2).mean()/.008**2
        if depth_prior is not None:
            ray,target,weight=depth_prior
            depth=((dn[:,:4]*ray).sum(2)-target)
            sigma=.012 if retain_depth else .023
            loss+=2.8*(weight[:,None]*depth.square()).sum()/(4*weight.sum())/sigma**2
        opt.zero_grad();loss.backward();opt.step()
        if epoch in (125,190,230):opt.param_groups[0]['lr']*=.46
    with torch.no_grad():_,thigh,shin,boot,_,dp,_=pose()
    a,b,c=[x.cpu().numpy() for x in (thigh,shin,boot)]
    root=p['pelvis_world_m'].copy();root[ii]+=dp.cpu().numpy();quat=p['local_quaternion'].copy()
    for bones,loc in ((hip,R[:,0,None].transpose(0,1,3,2)@a),
                      (knee,a.transpose(0,1,3,2)@b),(ankle,b.transpose(0,1,3,2)@c)):
        new=make_quat(loc);old=quat[np.ix_(ii,bones)]
        quat[np.ix_(ii,bones)]=np.where((new*old).sum(2,keepdims=True)<0,-new,new)
    quat[1:]*=np.cumprod(np.where((quat[1:]*quat[:-1]).sum(2)<0,-1.,1.),axis=0)[...,None]
    dest=path.parent/(version+'.npz')
    keys=[str(k) for k in np.atleast_1d(p.get('jump_leg_series_sha256',p.get('jump_leg_reads_sha256',[])))]
    digest=_sha256(reads)
    keys=list(dict.fromkeys([*keys,digest]))
    write_packet(dest,**dict(p,local_quaternion=quat,pelvis_world_m=root,jump_leg_reads_sha256=digest,
                             jump_leg_series_sha256=np.asarray(keys)))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'source_jump_leg_fit',source=_sha256(path),observations=_sha256(reads),path=str(dest),
        sha256=_sha256(dest),image_tracked_regions=len(flow))
    return dest


def combine_jumps(out,reference,partials,version):
    """Assemble independently fitted, disjoint jump intervals on the same programme."""
    fn=ProgrammeMotion(reference);base=fn.packet
    quat=base['local_quaternion'].copy();root=base['pelvis_world_m'].copy()
    used=np.zeros(len(root),bool);digests=[];parents=[]
    for path,reads in partials:
        other=ProgrammeMotion(path).packet;notes=observations(reads)
        digest=_sha256(reads)
        if (str(other['jump_leg_reads_sha256'])!=digest or notes['source_sha256']!=base['source_sha256']
                or str(other['source_sha256'])!=str(base['source_sha256'])):
            raise ValueError('Different source or jump measurements')
        for key in ('pts','time_base','betas','rest','parents','mount_local_m','mass_fraction','mass_offsets'):
            np.testing.assert_array_equal(base[key],other[key])
        lo,hi=notes['range'];rows=(fn.times>=lo)&(fn.times<=hi)
        if used[rows].any():raise ValueError('Overlapping fitted jumps')
        np.testing.assert_array_equal(other['pelvis_world_m'][~rows],base['pelvis_world_m'][~rows])
        qa=other['local_quaternion'];qb=base['local_quaternion']
        if np.max(np.minimum(np.linalg.norm(qa[~rows]-qb[~rows],axis=2),
                             np.linalg.norm(qa[~rows]+qb[~rows],axis=2)))>1.e-7:
            raise ValueError('Partial fit changed another action')
        quat[rows]=qa[rows];root[rows]=other['pelvis_world_m'][rows]
        used|=rows;digests.append(digest);parents.append(_sha256(path))
    quat[1:]*=np.cumprod(np.where((quat[1:]*quat[:-1]).sum(2)<0,-1.,1.),axis=0)[...,None]
    dest=reference.with_name(version+'.npz')
    write_packet(dest,**dict(base,local_quaternion=quat,pelvis_world_m=root,
                 jump_leg_reads_sha256=digests[-1],jump_leg_series_sha256=np.asarray(digests)))
    with np.load(reference.with_name(reference.stem+'_phase.npz')) as z:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'combine_disjoint_jump_regions',source=_sha256(reference),inputs=parents,observations=digests,
        path=str(dest),sha256=_sha256(dest))
    return dest


def review(reference,candidate,reads):
    from .programme_world_player import dump
    notes=observations(reads)
    with np.load(candidate) as packet:
        bindings=np.atleast_1d(packet.get('jump_leg_series_sha256',packet['jump_leg_reads_sha256']))
        if _sha256(reads) not in bindings or str(packet['source_sha256'])!=notes['source_sha256']:
            raise ValueError('Jump observations belong to a different solve')
        direct=set(packet.get('air_rocker_direct_pts',[]))
    checks=[dict(row) for row in notes['rows'] if row['role']=='check' and row['pts'] not in direct]
    metrics={}
    for name,par in [('before',reference),('after',candidate)]:
        fn=ProgrammeMotion(par)
        with np.load(par.with_suffix('')/(notes['shot']+'.npz')) as z:
            if str(z['source_sha256'])!=notes['source_sha256']:raise ValueError('Wrong jump source')
            for row in checks:
                i=np.searchsorted(z['pts'],row['pts'])
                if z['pts'][i]!=row['pts']:raise ValueError('Missing native jump exposure')
                boot=z['skate6_uv'][i];knees=z['joint55_uv'][i,[4,5]]
                foot=.12*boot[:,0]+.44*(boot[:,1]+boot[:,2])
                r={}
                for key,ids,pred in [('feet','foot_ids',foot),('knees','knee_ids',knees)]:
                    dst=np.asarray(row[key])
                    if len(dst)==1:
                        r[key+'_union_px']=float(np.linalg.norm(pred.mean(0)-dst[0]))
                    else:
                        distances=[np.linalg.norm(pred-dst,axis=1),np.linalg.norm(pred-dst[::-1],axis=1)]
                        assignment=int(row[ids][0]=='right') if ids in row else np.argmin(np.sum(distances,axis=1))
                        r[key+'_px']=distances[assignment].tolist()
                arcs=[]
                for points in row.get('visible_steel',[]):
                    rail=boot[:,3:];seg=np.diff(rail,axis=1);offset=np.asarray(points)[:,None,None]-rail[None,:,:-1]
                    u=np.clip((offset*seg).sum(-1)/(seg**2).sum(-1).clip(.04),0,1)
                    d=np.linalg.norm(offset-u[:,:,:,None]*seg,axis=-1).min(2)
                    arcs.append(float(d.mean(0).min()))
                r['steel_px']=arcs;row[name]=r
                if 'lower_foot_regions' in row:
                    fields=[]
                    for verts in row['lower_foot_regions']:
                        start,normal=polygon_normals(verts)
                        dist=((boot[:,3:,None]-start)*normal).sum(-1)
                        fields.append(np.maximum(0,dist.max(axis=(1,2))))
                    if len(fields)==1:r['lower_region_excess_px']=[float(fields[0].max())]
                    else:r['lower_region_excess_px']=[float(min(max(fields[0][0],fields[1][1]),max(fields[0][1],fields[1][0])))]
        metrics[name]={}
        for key in ('feet_px','feet_union_px','knees_px','steel_px','lower_region_excess_px'):
            values=[value for row in checks if key in row[name] for value in np.atleast_1d(row[name][key])]
            if values:metrics[name][key]=dict(n=len(values),median=float(np.median(values)),maximum=float(max(values)))
        lo,hi=notes['range'];ii=(fn.times>=lo)&(fn.times<=hi)
        angles=np.degrees(2*np.arccos(abs(fn.packet['local_quaternion'][ii,7:9,-1]).clip(0,1)))
        metrics[name]['ankle_max_deg']=angles.max(0).tolist()
    a,b=ProgrammeMotion(reference),ProgrammeMotion(candidate);lo,hi=notes['range']
    tt=np.arange(lo,hi+.0001,.0025)
    com_change=np.linalg.norm(a(tt)['com']-b(tt)['com'],axis=1)
    report=dict(source_sha256=notes['source_sha256'],parameter_sha256=_sha256(candidate),
                reference_sha256=_sha256(reference),reads_sha256=_sha256(reads),reads=str(reads),checks=checks,
                metrics=metrics,maximum_continuous_com_change_m=float(com_change.max()))
    dump(candidate.with_suffix('')/'jump_legs_review.json',report)
    dump(candidate.with_suffix('')/('jump_legs_'+_sha256(reads)[:16]+'.json'),report)
    return report
