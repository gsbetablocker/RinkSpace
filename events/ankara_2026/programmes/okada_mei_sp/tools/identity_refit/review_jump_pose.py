"""Audit all four jumps against original native steel pixels and the actual continuous geometry."""
import copy
import json
from pathlib import Path
import av
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from query_single_motion import ProgrammeMotion
from jump_pose_refit import OUT,BASE,WINDOWS,READINGS
from runner_image_review import WORK,read_json,write,digest
from joint_review import Model,SourceVideo,meta
from whole_camera_overlay import row_project


def quant(values):
    return dict(zip(('median','p90','maximum'),np.percentile(values,[50,90,100]).tolist()))


def renderer(motion):
    view=Model.__new__(Model)
    view.ref=motion.ref;view.cam=motion.camera;view.raster=None
    view.ref._render_body_surface=copy.copy(motion.ref.binding.surface)
    view.ref._render_body_surface._sample_double_cache=None
    return view


def raster_checks():
    chip=read_json(READINGS/'chip_meta.json')
    pixels=read_json(READINGS/'steel_source_pixels.json')
    ridges=read_json(READINGS/'native_ridges.json')
    masks=np.load(READINGS/'source_masks.npz')
    source=SourceVideo(meta['source']['path'],(1,12800))
    report={};rows=[]
    for folder in (BASE,OUT):
        m=ProgrammeMotion(folder);view=renderer(m)
        stats={}
        for name,a,b,off,on in WINDOWS:
            shots=chip[name];pts=np.asarray(shots['pts'])
            ids=np.searchsorted(m.pts,pts)
            assert np.array_equal(m.pts[ids],pts)
            sheets=[];group=[]
            for begin in range(0,len(ids),4):
                ii=ids[begin:begin+4]
                for j,mask in enumerate(view.masks(ii),start=begin):
                    stamp=int(pts[j]);x,y,r,v=shots['boxes'][j]
                    local=mask[y:v,x:r]
                    rail=(local>=4)&(local<=5)
                    dist=cv2.distanceTransform((~rail).astype('u1'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
                    record=dict(name=name,pts=stamp,folder=folder.name)
                    raw_points=[p for p in pixels if p['name']==name and p['pts']==stamp]
                    trace=[p for p in ridges if p['name']==name and p['pts']==stamp and
                           not ((name=='3T' and j==24 and p['slot']==1) or
                                (name=='2A' and 57<=j<=65 and p['kind']=='bright'))]
                    for kind,entries in [('marked',raw_points),('ridge',trace)]:
                        if entries:
                            uv=np.vstack([p['clicks'] if kind=='marked' else np.asarray(p['uv'])-[x,y] for p in entries])
                            px=np.rint(uv).astype(int)
                            if len(px):
                                error=dist[px[:,1].clip(0,v-y-1),px[:,0].clip(0,r-x-1)]
                                record[kind]=quant(error)
                    boot=cv2.resize((local>=2).astype('u1'),(200,104),interpolation=cv2.INTER_NEAREST).astype(bool)
                    ref=masks[name][j].any(0)
                    if ref.any():
                        record['boot_union_iou']=float((ref&boot).sum()/max(1,(ref|boot).sum()))
                    group.append(record);rows.append(record)
                    if folder==OUT:
                        raw=source.read(stamp)[y:v,x:r].copy()
                        for value,color in [(2,(255,160,30)),(3,(73,172,255)),(4,(255,160,30)),(5,(73,172,255))]:
                            paths,_=cv2.findContours((local==value).astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                            cv2.drawContours(raw,paths,-1,color,1)
                        pane=cv2.resize(raw,(188,99),interpolation=cv2.INTER_AREA)
                        cv2.rectangle(pane,(0,0),(62,15),(18,20,25),-1)
                        cv2.putText(pane,f'{stamp/12800:.3f}',(2,12),0,.37,(255,255,255),1,cv2.LINE_AA)
                        sheets.append(pane)
            if sheets:
                sheets.extend([np.zeros_like(sheets[0])]*((-len(sheets))%8))
                rgb=np.vstack([np.hstack(sheets[i:i+8]) for i in range(0,len(sheets),8)])
                cv2.imwrite(str(OUT/(name+'_skates.jpg')),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            stats[name]=dict(frames=len(ids))
            for kind in ('marked','ridge'):
                values=[g[kind]['median'] for g in group if kind in g]
                stats[name][kind]=dict(frames=len(values),**quant(values))
            vals=[g['boot_union_iou'] for g in group if 'boot_union_iou' in g]
            if vals:stats[name]['boot_union_iou']=quant(vals)
        report[folder.name]=stats
    write(OUT/'jump_rasters.json',dict(models=[digest(p/'candidate.npz') for p in (BASE,OUT)],summary=report,frame_rows=rows))


def trajectory_checks(affected=None):
    from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
    m=ProgrammeMotion(OUT);old=ProgrammeMotion(BASE)
    trajectory=BladeTrajectory(OUT/'trajectory.npz')
    t=m.pts/12800
    inside=np.zeros(len(t),bool)
    windows=WINDOWS if affected is None else affected
    for _,a,b,_,_ in windows:inside|=(t>=a)&(t<=b)
    equality={}
    with np.load(WORK/'visible_programme/wholebody133.npz') as raw:
        np.testing.assert_array_equal(raw['pts'],m.pts)
        body_target=raw['raw'][:,:17,:2]
    body_errors={}
    with np.load(OUT/'result.npz') as z,np.load(BASE/'result.npz') as prev:
        for field in ('Q_world_mid','P_world_mid','native22_world_mid','local_R_mid','hand_local_R_mid',
                      'COCO_uv','equipment_uv','skate_edge_world_mid','com_world_mid'):
            v,p=z[field],prev[field]
            identical=np.array_equal(v[~inside],p[~inside],equal_nan=True)
            equality[field]=dict(exact=identical,maximum=float(np.nanmax(np.abs(v[~inside]-p[~inside]))))
            assert equality[field]['maximum']<1e-8,field
        for label,packet in [('previous',prev),('current',z)]:
            errors=np.linalg.norm(packet['COCO_uv']-body_target,axis=-1)
            for name,a,b,off,on in WINDOWS:
                window=(t>=a)&(t<=b)
                body_errors.setdefault(name,{})[label]=dict(
                    all=quant(errors[window]),knees_ankles=quant(errors[window,13:17]),
                    flight_knees_ankles=quant(errors[(t>=off)&(t<=on),13:17]))
    min_norm=1.
    mount=m.ref.continuous_skate_mount
    orientation_curves=(mount.jump_absolute or [c[-1] for c in mount.jump_curves])+mount.exit_leg
    for curve in orientation_curves:
        x=curve.x;v=curve(x);s=curve(x,1)*np.r_[np.diff(x),0][:,None,None]
        d=curve(x,1)[1:]*np.diff(x)[:,None,None]
        hull=np.stack([v[:-1],v[:-1]+s[:-1]/3,v[1:]-d/3,v[1:]],1)
        axis=v[:-1]+v[1:];axis/=np.linalg.norm(axis,axis=-1,keepdims=True)
        min_norm=min(min_norm,float((hull*axis[:,None]).sum(-1).min()))
    assert min_norm>0
    for c in (.0031,.0113,.0179):
        st=t[:-1]+c
        active=np.logical_or.reduce([(st>a)&(st<b) for _,a,b,_,_ in windows])
        indices=np.linspace(0,(~active).sum()-1,80,dtype=int)
        tt=st[~active][indices]
        lhs=m(tt,surface=False);rhs=old(tt,surface=False)
        for k in ('root_m','body_local_rotation','native55_m','shoe_nodes_m','blade_centerline_m'):
            np.testing.assert_array_equal(lhs[k],rhs[k],err_msg=k)
    cases={}
    for name,a,b,off,on in WINDOWS:
        tt=np.arange(round(a*200),round(b*200)+1)/200.
        full=m(tt,surface=False)
        compact=trajectory(tt)
        np.testing.assert_allclose(compact['origin_m'],full['boot_origin_m'],atol=2e-8,rtol=0)
        np.testing.assert_allclose(compact['running_edges_m'].mean(2),full['blade_centerline_m'],atol=2e-8,rtol=0)
        rec={}
        for label,packet in [('previous',old(tt,surface=False)),('current',full)]:
            seg=(tt>=off)&(tt<=on)
            sec=tt[seg]-off
            com=packet['system_com_m'][seg]
            gravity=np.stack([0*sec,0*sec,-4.905*sec**2],1)
            design=np.stack([np.ones_like(sec),sec],axis=1)
            residual=com-gravity-design@np.linalg.lstsq(design,com-gravity,rcond=None)[0]
            free_quadratic=np.linalg.lstsq(np.column_stack([design,.5*sec**2]),com,rcond=None)[0]
            J=packet['native22_m']
            loc=packet['body_local_rotation']
            foot=(J[:,7]-J[:,8])
            knee=(J[:,4]-J[:,5])
            blade=packet['blade_centerline_m'][:,:,40]
            phases=[]
            for phase in range(4):
                velocity=np.diff(blade[phase::4],axis=0)/.02
                changes=np.linalg.norm(np.diff(velocity,axis=0),axis=-1)
                moving=(np.linalg.norm(velocity[1:],axis=-1)>.5)&(np.linalg.norm(velocity[:-1],axis=-1)>.5)
                reverse=((velocity[1:]*velocity[:-1]).sum(-1)<0)&moving
                phases.append(dict(offset_ms=phase*5,velocity_change_mps=quant(changes),
                                   reversals=reverse.sum(axis=0).tolist()))
            d=Rotation.from_matrix((loc[:-4:4].swapaxes(-1,-2)@loc[4::4]).reshape(-1,3,3)).magnitude().reshape(-1,21)
            d=np.rad2deg(d[:,[0,1,3,4,6,7]])
            heading=np.unwrap(np.arctan2(*(J[seg,1]-J[seg,2])[:,[1,0]].T))
            rec[label]=dict(airtime_s=float(sec[-1]),height_cm=100*float(com[:,2].max()-com[0,2]),
                horizontal_distance_m=float(np.linalg.norm(com[-1,:2]-com[0,:2])),
                ballistic_rms_xyz_cm=(100*np.sqrt((residual**2).mean(0))).tolist(),
                free_fit_acceleration_xyz_mps2=free_quadratic[-1].tolist(),
                blade_motion=phases,
                ballistic_max_error_cm=100*float(np.linalg.norm(residual,axis=1).max()),
                lowest_steel_z_at_off_on_cm=(100*packet['lowest_steel_m'][seg][:,:,-1][[0,-1]]).tolist(),
                airborne_hip_axis_revolutions=float(np.ptp(heading)/(np.pi*2)),
                local_leg_step_deg=quant(d),ankle_separation_cm=(100*np.linalg.norm(foot[seg],axis=1)).round(2).tolist(),
                knee_separation_cm=(100*np.linalg.norm(knee[seg],axis=1)).round(2).tolist())
        around=m(np.array([off-.001,off+.001,on-.001,on+.001]),surface=False)['contact_mode']
        if len(m.jump_contacts):
            assert around[0] and around[-1] and np.all(around[1:3]==0)
        cases[name]=dict(source_range=[a,b],source_flight=[off,on],contact_one_ms_either_side=around.tolist(),**rec)
    write(OUT/'jump_trajectory_check.json',dict(candidate=digest(OUT/'candidate.npz'),frames=len(t),
         outside_frames=int((~inside).sum()),off_frame_outside_checks=240,exact=equality,cases=cases,
         quaternion_norm_lower_bound=min_norm,body_source_keypoints_px=body_errors,
         metric_scale='programme model metres',gravity='flight prior, RMS against fixed g and constant horizontal velocity'))


def mesh_views():
    """Draw the actual skin and rigid skates from a pelvis-following review camera."""
    m=ProgrammeMotion(OUT)
    atlas=[]
    for name,a,b,off,on in WINDOWS:
        times=np.linspace(off-.10,on+.24,10)
        q=m(times,surface=True)
        for angle in (.45,1.75):
            strip=[]
            for i,t in enumerate(times):
                joints=q['native22_m'][i]
                side=joints[1,:2]-joints[2,:2]
                side=side/np.linalg.norm(side)
                side=np.r_[side,0.]
                forward=np.cross([0.,0.,1.],side)
                horizontal=side*np.cos(angle)+forward*np.sin(angle)
                depth=np.cross(horizontal,[0.,0.,1.])
                clouds=[q['body_vertices_m'][i]]
                faces=[q['body_faces']]
                colors=[np.tile([130,176,176],(len(faces[0]),1))]
                for foot,col in enumerate([[240,159,63],[77,174,248]]):
                    for v,f in [('shoe_lower_m','shoe_lower_faces'),('shoe_upper_m','shoe_upper_faces')]:
                        faces.append(q[f]+sum(map(len,clouds)))
                        clouds.append(q[v][i,foot])
                        colors.append(np.tile(col,(len(faces[-1]),1)))
                vertices=np.vstack(clouds)-joints[0];tri=np.vstack(faces)
                frame=np.full((201,119,3),29,'u1')
                vertices=vertices[...,:3]
                xy=np.rint(np.stack([59+101*(vertices@horizontal),90-101*vertices[:,2]],1)).astype('i4')[tri]
                normal=np.cross(vertices[tri[:,1]]-vertices[tri[:,0]],vertices[tri[:,2]]-vertices[tri[:,0]])
                normal/=np.linalg.norm(normal,axis=1,keepdims=True).clip(1e-9)
                shade=.56+.44*np.abs(normal@(depth*.82+np.array([0,0,.5])))
                rgb=(np.vstack(colors)*shade[:,None]).astype('u1').tolist()
                for k in (vertices@depth)[tri].mean(1).argsort():
                    cv2.fillConvexPoly(frame,xy[k],rgb[k])
                cv2.putText(frame,f'{name} {t:.3f}',(2,195),0,.37,(235,235,235),1,cv2.LINE_AA)
                strip.append(frame)
            atlas.append(np.hstack(strip))
    cv2.imwrite(str(OUT/'jump_mesh_views.jpg'),cv2.cvtColor(np.vstack(atlas),cv2.COLOR_RGB2BGR))


def clock_check():
    from review_single_motion import draw_source_clock
    with np.load(OUT/'modes.npz') as modes:
        pts=modes['pts']
    scores=[]
    with av.open(str(OUT/'native_nodes.mp4')) as video:
        stream=video.streams.video[0]
        for i,frame in enumerate(video.decode(stream)):
            assert round(float(frame.pts*frame.time_base)*12800)==int(pts[i]-pts[0])
            plane=frame.planes[0]
            y=np.frombuffer(plane,np.uint8).reshape(-1,plane.line_size)
            actual=y[frame.height-58:frame.height-21,28:239]>125
            ref=draw_source_clock(np.zeros((80,260,3),'u1'),pts[i],[1,12800])[22:59,28:239,0]>134
            scores.append(float((actual&ref).sum()/(actual|ref).sum()))
    assert len(scores)==len(pts) and min(scores)>.90
    write(OUT/'clock_readback.json',dict(frames=len(pts),first=int(pts[0]),last=int(pts[-1]),
          source_time_base=[1,12800],minimum_glyph_iou=min(scores),video_sha256=digest(OUT/'native_nodes.mp4')))


def player_check(affected=None):
    from rinkspace.viewer3d.data import ResultCatalog
    cat=ResultCatalog(config=OUT/'viewer3d.json')
    cache,_=cat.cache_path(cat.config['default_variant'])
    meta=read_json(cache/'metadata.json')
    m=ProgrammeMotion(OUT);t=m.pts/12800
    windows=WINDOWS if affected is None else affected
    rows=np.flatnonzero(np.logical_or.reduce([(t>=a)&(t<=b) for _,a,b,_,_ in windows]))
    key=digest(OUT/'candidate.npz');result=digest(OUT/'result.npz')
    assert key==meta['variant']['parameter_sha256'] and result==meta['variant']['result_sha256']
    assert Path(meta['source_result']).resolve()==(OUT/'result.npz').resolve()
    skin=np.load(cache/'vertices.npy',mmap_mode='r')
    with np.load(cache/'state.npz') as packet:
        np.testing.assert_array_equal(packet['pts'],m.pts)
        lower=packet['skate_lower'][rows];upper=packet['skate_upper'][rows]
    bounds=np.zeros(3)
    for begin in range(0,len(rows),10):
        ids=rows[begin:begin+10];s=slice(begin,begin+len(ids));model=m(t[ids],surface=True)
        errors=[np.max(np.abs(a-model[k])) for a,k in [(skin[ids],'body_vertices_m'),
                (lower[s],'shoe_lower_m'),(upper[s],'shoe_upper_m')]]
        bounds=np.maximum(bounds,errors)
    assert len(skin)==len(m.pts) and max(bounds)<3e-5
    write(OUT/'player_mesh_check.json',dict(model=key,result=result,cache=str(cache),frames=len(skin),
          checked_jump_exposures=len(rows),vertices_per_frame=skin.shape[1],
          max_sampled_vertex_difference_m=float(bounds.max()),skin_lower_upper_maximum_m=bounds.tolist()))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=('raster','trajectory','mesh','clock','player'))
    parser.add_argument('--model',type=Path)
    args=parser.parse_args()
    if args.model:OUT=args.model.resolve()
    {'raster':raster_checks,'trajectory':trajectory_checks,'mesh':mesh_views,'clock':clock_check,'player':player_check}[args.kind]()

