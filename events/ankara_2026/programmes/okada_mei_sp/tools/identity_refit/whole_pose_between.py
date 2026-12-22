"""Resolve new subframe surface crossings and recheck their native source footprints."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from query_single_motion import ProgrammeMotion
from whole_pose_audit import BASE,OUT,SurfaceAudit,log
from whole_pose_repair import save
from whole_pose_source import baseline,taper,scores,initialize
from runner_image_review import digest,read_json


def clean():
    src=OUT/'complete';prev=OUT/'reviewed';dest=OUT/'programme_final';m=ProgrammeMotion(src)
    t=m.pts/12800.;between=(t[1:]+t[:-1])*.5
    with np.load(src/'candidate.npz') as z:
        x=z['csk_anatomy_controls'];bones=z['csk_anatomy_bones']
        pelvis={k[4:]:z[k] for k in ('csk_pelvis_seconds','csk_pelvis_offset_m')}
    with np.load(prev/'candidate.npz') as z:previous=z['csk_anatomy_controls']
    with np.load(OUT/'baseline_scan.npz') as z:native0=z['counts']
    with np.load(OUT/'original_half.npz') as z:half0=z['counts']
    with np.load(OUT/'complete_scan.npz') as z:native_packet=dict(z)
    with np.load(OUT/'reviewed_half.npz') as z:half_packet=dict(z)
    native=native_packet['counts'];half=half_packet['counts'];pairs=native_packet['pairs']
    with np.load(prev/'pixel_errors.npz') as z:actual=np.column_stack([z[k] for k in ('boot','steel','missed_boot','missed_steel','body_iou')])
    source=baseline()
    cache=Path(read_json(BASE/'player_mesh_check.json')['cache'])
    with np.load(cache/'state.npz') as z:
        surface=SurfaceAudit(m,{k:z[k][:1] if k in ('skate_lower','skate_upper') else z[k]
                     for k in ('skate_lower','skate_upper','skate_lower_faces','skate_upper_faces')})
    def geom(clock,idx,counts):
        for j in range(0,len(idx),16):
            ix=idx[j:j+16];q=m(clock[ix],surface=True)
            vertices=np.concatenate([q['body_vertices_m'],q['shoe_lower_m'][:,0],q['shoe_upper_m'][:,0],
                              q['shoe_lower_m'][:,1],q['shoe_upper_m'][:,1]],1)
            counts[ix]=surface.scan(vertices)[0]
    groups=[(1,3,12),(2,4,13),(5,7,9),(6,8,10),(0,11)]
    slices=[slice(0,7),slice(7,14),slice(14,21),slice(21,28),slice(28,49)]
    changed=(previous!=x).any(1);iteration=0;original=x.copy();init_pelvis=pelvis['pelvis_offset_m'].copy()
    pi=np.abs((pelvis['pelvis_seconds']+m.start)[:,None]-t).argmin(1)
    with ProcessPoolExecutor(max_workers=4,initializer=initialize) as pool:
        while True:
            mount=m.ref.continuous_skate_mount;mount.set_anatomy(x,bones)
            mount.set_pelvis_offset(pelvis['pelvis_seconds'],pelvis['pelvis_offset_m'])
            footprint=np.convolve(changed.astype(int),np.ones(7,int),'same')>0
            ix=np.flatnonzero(footprint)
            if iteration:geom(t,ix,native)
            geom(between,np.flatnonzero(footprint[:-1]|footprint[1:]),half)
            if len(ix):
                file=OUT/f'between_choice_{iteration:02d}.npz';np.savez_compressed(file,controls=x,bones=bones,**pelvis)
                actual[ix]=scores(pool,file,ix,source)[ix]
            gear=((np.nan_to_num(actual[:,:4]-source[:,:4])>1e-7)|(actual[:,4:8]>source[:,4:8])|
                       (np.isfinite(source[:,:4])&~np.isfinite(actual[:,:4]))).any(1)
            fg=np.nan_to_num(actual[:,-1]-source[:,-1])
            drop=fg<np.where((t>=116.74)&(t<=118.98),-.018,-.008)
            hbad=~half0.any(1)&half.any(1);nbad=~native0.any(1)&native.any(1)
            log('subframe clearance',iteration=iteration,updated=len(ix),new_half=int(hbad.sum()),
                new_native=int(nbad.sum()),optical=int((gear|drop).sum()))
            if not (hbad.any() or nbad.any() or (gear|drop).any()):break
            before=x.copy();p0=pelvis['pelvis_offset_m'].copy()
            for tag,cols in zip(groups,slices):
                relevant=np.isin(pairs,tag).any(1)
                h=hbad&half[:,relevant].any(1);b=nbad&native[:,relevant].any(1)
                affected=b|np.r_[h,False]|np.r_[False,h]|gear|drop
                if iteration>=2:affected=nbad|np.r_[hbad,False]|np.r_[False,hbad]|gear|drop
                amount=(.35,.6,1.)[min(iteration,2)]
                keep=1-amount*(1-taper(affected,3))
                x[:,cols]*=keep[:,None]
            if iteration>=1:
                bad=nbad|np.r_[hbad,False]|np.r_[False,hbad]|gear|drop
                pelvis['pelvis_offset_m']*= (1-min(1.,.25*iteration)*(1-taper(bad,3)[pi]))[:,None]
            changed=(before!=x).any(1)
            if np.any(p0!=pelvis['pelvis_offset_m']):changed[pi]=True
            if not changed.any():raise RuntimeError('Subframe discrepancy with identical local trajectory')
            iteration+=1
    save(x,bones,dest,pelvis);key=digest(dest/'candidate.npz')
    native_packet.update(model=key,counts=native);half_packet.update(model=key,counts=half)
    # Witness face IDs inherited from an older pose are not evidence for the new pose.
    for p in (native_packet,half_packet):p.pop('witness',None)
    np.savez_compressed(OUT/'programme_final_scan.npz',**native_packet)
    np.savez_compressed(OUT/'programme_final_half.npz',**half_packet)


if __name__=='__main__':clean()
