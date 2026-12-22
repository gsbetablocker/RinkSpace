"""Native-camera review with development, cold withheld and full-data reconstruction roles."""
from pathlib import Path
import sys,os,json,warnings
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,cv2
from joint_identity import resolve
from scipy.spatial import cKDTree
from joint_evidence import WORK,BASE,PREVIOUS,PROGRAM,OBS,digest,protocol,partition,write
sys.path.insert(0,str(PREVIOUS))
from render_review import Model,meta,SourceVideo,paint,fit_tile,label
from motion_overlay import moving_projection
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from PIL import Image

JUMPS=[('3F',48.24,48.70),('3T',49.64,50.02),('2A',77.76,78.14),('3Lz',117.32,117.70)]
def stat(x):
    a=np.asarray(x);a=a[np.isfinite(a)]
    if not len(a):return dict(n=0)
    q=np.percentile(a,[50,95,100])
    return dict(n=int(len(a)),median=round(float(q[0]),3),p95=round(float(q[1]),3),maximum=round(float(q[2]),3))
def nanmedian(x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);return np.nanmedian(x,axis=-1)

def contours(mask):
    path,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    return np.concatenate(path)[:,0,:] if path else np.empty((0,2))

def evaluate(mode,role,mesh_all=False):
    path=WORK/mode;model=Model(path);ref=model.ref;pts=ref.p['pts'];sec=pts/12800
    cfg=protocol();test,guard=partition(sec,cfg);idx=np.arange(len(pts))
    select=~guard if role=='development' else test if role=='held' else np.ones(len(idx),bool)
    if role!='development':
        frozen=json.loads((WORK/'freeze.json').read_text('utf8'))
        assert frozen['solver']==digest(Path(__file__).with_name('joint_programme.py'))
    okidx=idx[select];obs=np.load(OBS/'body_track_source.npz');order=obs['model_joint_ids'].argsort(1)
    target=np.take_along_axis(obs['uv'],order[:,:,None],1);use=np.take_along_axis(obs['use'],order,1)
    sh=np.load(OBS/'shoe_occlusion_source.npz');bounds=sh['region'];visible=sh['boundary_valid']&sh['visible'][:,:,None]&(sh['role']==1)[:,:,None]
    available=~guard if role=='development' else np.ones(len(pts),bool)
    observed_id=resolve(target,use&available[:,None],bounds,visible,sh['shot_ids'],available)
    measured=np.load(WORK/'source_steel.npz')['uv'];cuff=np.load(PROGRAM/'flip_feet_1121/rgb_cuffs.npz')
    raw=np.load(PROGRAM/'flip_feet_1121/all_exposures.npz');previous=raw['joint_error_candidate'];base=raw['joint_error_r16']
    rb=np.load(BASE/'result.npz');gr=json.loads(str(rb['grasp_geometry_json']));grip=json.loads(str(rb['grasp_relations_json']))['grip_interval']
    mass=ContinuousMassGeometry(ref);gp=BladeTrajectory(path/'trajectory.npz')
    geometry=ref.binding.packet();ring_ids=np.unique(geometry['collar'])
    params=np.load(path/'trajectory.npz');line=params['edges_local'][:,::5].mean(0)
    ring=geometry['upper'][ring_ids]
    ring_order=np.argsort(np.arctan2((ring-ring.mean(0))[:,1],(ring-ring.mean(0))[:,0]))
    ring=ring[ring_order]
    uv=np.full((len(pts),17,2),np.nan);edgeuv=np.full((len(pts),2,len(line),2),np.nan)
    collar=np.full((len(pts),2),np.nan);targets=cuff['uv'];cuff_use=cuff['score']>14
    for a in range(0,len(okidx),40):
        ii=okidx[a:a+40];times=(ref.times[ii,None]+model.cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)).ravel()
        st=ref.at(times);fk=fk_state(ref,st,np.zeros((len(times),69)));j=ref.world(st)['coco']
        deformation=ref.binding.deformation(fk['native'],fk['frames'],skate_relative_R=fk['skate_relative_R'])
        local=np.concatenate((np.broadcast_to(line,(*fk['O'].shape[:2],*line.shape)),ref.binding.deform(ring,deformation)),axis=2)
        e=fk['O'][:,:,None]+np.einsum('nfij,nfvj->nfvi',fk['R'],local)
        pix=moving_projection(model.cam,np.concatenate((j,e.reshape(len(j),-1,3)),1).reshape(len(ii),5,-1,3),ii)['uv']
        uv[ii]=pix[:,:17];shoe=pix[:,17:].reshape(len(ii),2,-1,2);edgeuv[ii]=shoe[:,:,:len(line)]
        for j,i in enumerate(ii):
            for foot in np.flatnonzero(cuff_use[i]&np.isfinite(targets[i]).all(-1)):
                poly=shoe[j,foot,len(line):].astype('f4')
                if np.isfinite(poly).all():
                    collar[i,foot]=max(0.,-cv2.pointPolygonTest(poly,tuple(map(float,targets[i,foot])),True))
    err=np.linalg.norm(uv-target,axis=2);err[~use]=np.nan
    div=edgeuv[:,:,1:]-edgeuv[:,:,:-1];off=measured[:,:,:,None]-edgeuv[:,:,None,:-1]
    alpha=np.clip((div[:,:,None]*off).sum(-1)/np.maximum(.001,(div**2).sum(-1)[:,:,None]),0,1)
    steel=np.sqrt(((off-alpha[...,None]*div[:,:,None])**2).sum(-1).min(-1))
    # Evaluate dynamics at real exposure times. Never differentiate across a camera cut.
    base_pose=ref.at(ref.times);fk=fk_state(ref,base_pose,np.zeros((len(pts),69)));centers,rotation=mass.from_pose(fk);com=mass.com(centers)
    track=gp(sec);clear=track['lowest_steel_m'][...,2]*100
    edges=track['running_edges_m'];ori=track['boot_rotation'];origin=track['origin_m']
    local=np.einsum('nfji,nfj->nfi',ori,track['lowest_steel_m']-origin)
    vel=(origin[2:]-origin[:-2]+np.einsum('nfij,nfj->nfi',ori[2:]-ori[:-2],local[1:-1]))/.04
    heading=ori[1:-1,:,:2,0];speed=abs((vel[:,:,:2]*heading[:,:,::-1]*[-1,1]).sum(-1))/np.maximum(np.linalg.norm(heading,axis=-1),.001)
    shots=rb['source_shot_ids'];speed[shots[2:]!=shots[:-2]]=np.nan;speed[np.linalg.norm(heading,axis=-1)<.40]=np.nan
    transverse=np.full_like(clear,np.nan);transverse[1:-1]=speed
    review=np.load(PROGRAM/'body_transfer_1119/review_arrays.npz')
    stance=(review['kind'][:,None]=='reviewed_stance')&(review['foot'][:,None]==np.arange(2))&select[:,None]
    # Palm finder uses the same material patch as the scene export (incl. shaped hand geometry).
    from calibration.program_tracking.body_tracking import continuous_physics
    R=fk['Q'][:,None]@fk['frames']
    world=fk['native_world']*ref.binding.ratio;oldR=rb['native_body_FK_world_R_mid'];oldP=rb['native22_world_mid']
    att=np.einsum('nji,nj->ni',oldR[:,20],rb['grasp_palm_world_mid']-oldP[:,20])
    if mode=='blind':
        from joint_programme import strip
        att=strip(att,guard)
    palm=world[:,20]+np.einsum('nij,nj->ni',R[:,20],att)
    seg=origin[:,0,None]+np.einsum('nij,vj->nvi',ori[:,0],np.asarray(gr['segment_local_solver'])*ref.binding.ratio)
    va,ab=palm-seg[:,0],seg[:,1]-seg[:,0];q=np.clip((va*ab).sum(-1)/(ab**2).sum(-1),0,1);gap=100*np.linalg.norm(va-q[:,None]*ab,axis=-1)
    grab=(pts>=grip['start_pts'])&(pts<=grip['end_pts'])&select
    metrics={}
    for name,sl in [('upper',slice(5,11)),('hips',slice(11,13)),('knees',slice(13,15)),('ankles',slice(15,17))]:
        metrics[name]=dict(r16=stat(base[select,sl]),previous=stat(previous[select,sl]),joint=stat(err[select,sl]))
    corrected_target=np.where((observed_id[:,1]>.5)[:,None,None],target[:,[16,15]],target[:,15:17])
    corrected_mask=np.where((observed_id[:,1]>.5)[:,None],use[:,[16,15]],use[:,15:17])
    assoc_error=np.linalg.norm(uv[:,15:]-corrected_target,axis=-1);assoc_error[~corrected_mask]=np.nan
    metrics['source_associated_ankles_px']=stat(assoc_error[select])
    metrics['steel_point_curve_px']=stat(steel[select]);metrics['grasp_cm']=stat(gap[grab]);metrics['stance_height_cm']=stat(abs(clear[stance]));metrics['stance_lateral_mps']=stat(transverse[stance])
    momentum=np.full_like(com,np.nan);momentum[1:-1]=mass.H(ref.times,centers,rotation)[0]
    metrics['cuff_outside_opening_px']=stat(collar[select])
    metrics['below_ice_cm']=stat(np.maximum(0,-clear[select]));flights={}
    for name,left,right in JUMPS:
        on=(sec>=left)&(sec<=right)&select
        if on.sum()<5:continue
        dt=sec[on]-sec[on].mean();cc=com[on];quad=np.polyfit(dt,cc[:,2],2)
        horizontal=np.polyfit(dt,cc[:,:2],1);res=cc[:,:2]-(dt[:,None]*horizontal[:1]+horizontal[1:])
        mh=momentum[on];level=np.linalg.norm(mh.mean(0))
        flights[name]=dict(n=int(on.sum()),g=round(float(2*quad[0]),2),horizontal_rmse_mm=round(float(np.sqrt((res**2).sum(1).mean())*1000),2),
            angular_relative_rms=round(float(np.sqrt(np.square(mh-mh.mean(0)).sum(1).mean())/max(.0001,level)),3))
    metrics['flight']=flights
    # Keep an exact, depth-tested contour check on every protected exposure.
    raster_ids=okidx if mesh_all or role=='held' else okidx[::17]
    arc=np.full((len(pts),2),np.nan);metal=np.full_like(arc,np.nan);foreground=np.full(len(pts),np.nan)
    with np.load(OBS/'person_foreground.npz') as fg:
        crop=fg['bounds'];fg_active=fg['active'];fg_mask=fg['distance']<1e-4
    for k in range(0,len(raster_ids),5):
        ii=raster_ids[k:k+5]
        for i,m in zip(ii,model.masks(ii)):
            if fg_active[i]:
                x,y,r,b=crop[i];obs_mask=fg_mask[i]
                mask=cv2.resize(np.uint8(m[y:b,x:r]>0),(96,96),interpolation=cv2.INTER_AREA)>0
                foreground[i]=(obs_mask&mask).sum()/max(1,(obs_mask|mask).sum())
            for f in range(2):
                box=contours((m==2+f)|(m==4+f));v=visible[i,f]&np.isfinite(bounds[i,f]).all(1)
                if len(box) and v.sum()>=8:arc[i,f]=np.median(cKDTree(box).query(bounds[i,f,v])[0])
                run=contours(m==4+f);v=np.isfinite(measured[i,f]).all(1)
                if len(run) and v.any():metal[i,f]=np.median(cKDTree(run).query(measured[i,f,v])[0])
    oldarc=raw['shoe_arc_median_px'];shared=np.isfinite(arc)&np.isfinite(oldarc).all(0)
    metrics['visible_shoe_arc_px']=dict(joint=stat(arc[shared]),r16=stat(oldarc[0][shared]),previous=stat(oldarc[1][shared]),rendered=int(len(raster_ids)),missing_with_source=int(((visible.sum(-1)>=8)&~np.isfinite(arc))[raster_ids].sum()))
    metrics['visible_steel_px']=stat(metal);metrics['foreground_8px_envelope_iou']=stat(foreground);metrics['sample_frames']=len(okidx)
    metrics['by_shot']={s:dict(frames=int((select&(shots==s)).sum()),ankle=stat(err[(shots==s)&select,15:]),shoe=stat(arc[shots==s])) for s in np.unique(shots)}
    metrics['candidate_sha256']=digest(path/'candidate.npz')
    out=WORK/(mode+'_'+role);np.savez_compressed(out.with_suffix('.npz'),pts=pts,selected=select,joint_error=err,source_associated_ankles=assoc_error,
        source_leg_identity=observed_id,shoe_arc=arc,visible_steel=metal,steel_curve=steel,cuff_outside=collar,foreground_iou=foreground,grasp_cm=gap,clear_cm=clear,transverse_mps=transverse,com=com)
    write(out.with_suffix('.json'),metrics)
    print(mode,role,{k:metrics[k] for k in ['upper','ankles','visible_shoe_arc_px','visible_steel_px','grasp_cm','stance_height_cm','stance_lateral_mps']},flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['blind','delivery']);p.add_argument('role',choices=['development','held','whole']);p.add_argument('--all-mesh',action='store_true')
    a=p.parse_args();evaluate(a.mode,a.role,a.all_mesh)
