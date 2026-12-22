"""Test complete jump contact windows with exact ballistic COM and zero steel height at both proposed times."""
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from joint_evidence import WORK,OBS,write,digest
from joint_delivery import FINAL
from joint_validation import JUMPS,stat
from fit_transitions import bind,prepared
from motion_overlay import moving_projection
from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory

def run():
    root=WORK/'named_delivery';ref,cam,*_=bind(prepared,root/'source.json',root/'candidate.npz')
    blades=BladeTrajectory(root/'trajectory.npz');mass=ContinuousMassGeometry(ref);pts=ref.p['pts'];clock=pts/12800
    z=np.load(OBS/'body_track_source.npz');order=z['model_joint_ids'].argsort(1)
    det=np.take_along_axis(z['uv'],order[:,:,None],1);has=np.take_along_axis(z['use'],order,1)
    with np.load(root/'modes.npz') as z:uncertain=z['uncertain_source'];identity=z['identity']
    swapped=identity[:,1]>.5
    for j in (13,15):
        det[swapped,j:j+2]=det[swapped,j:j+2][:,::-1];has[swapped,j:j+2]=has[swapped,j:j+2][:,::-1]
    with np.load(OBS/'shoe_occlusion_source.npz') as z:shoe_seen=z['visible']&(z['role']==1)
    segments=np.flatnonzero(np.diff(np.r_[False,uncertain,False].astype(int))).reshape(-1,2);allresults={}
    for name,core0,core1 in JUMPS:
        take=min(segments,key=lambda ab:abs(clock[ab[1]-1]-core0))
        land=min(segments,key=lambda ab:abs(clock[ab[0]]-core1))
        bounds=np.array([[clock[take[0]]-.02,clock[take[1]-1]],[clock[land[0]],clock[land[1]-1]+.02]])
        starts=np.arange(round(bounds[0,0]*200),round(bounds[0,1]*200)+1)/200
        ends=np.arange(round(bounds[1,0]*200),round(bounds[1,1]*200)+1)/200
        if name=='3F':starts=np.unique(np.r_[starts,48.196])
        tt=np.unique(np.r_[np.arange(round((bounds[0,0]-.04)*400),round((bounds[1,1]+.04)*400)+1)/400,starts,ends])
        state=fk_state(ref,ref.at(tt-clock[0]),np.zeros((len(tt),69)));com=mass.com(mass.from_pose(state)[0]);cc=CubicSpline(tt,com)
        clearance=blades(tt)['lowest_steel_m'][:,:,2]
        ii=np.where((clock>=bounds[0,0]-1e-7)&(clock<=bounds[1,1]+1e-7))[0]
        tm=clock[ii];center=cc(tm);tn=ref.times[ii,None]+cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)
        st=ref.at(tn.ravel());fk=fk_state(ref,st,np.zeros((tn.size,69)))
        ends_local=blades.local_ends
        shoe=fk['O'][:,:,None]+np.einsum('nfij,pj->nfpi',fk['R'],ends_local)
        body=ref.world(st)['coco'];nodes=np.concatenate([body,shoe.reshape(tn.size,-1,3)],1).reshape(len(ii),5,21,3)
        rawsteel=np.load(WORK/'source_steel.npz')['uv'][ii]
        line=blades.local_edges.mean(0)[::5]
        steel_nodes=(fk['O'][:,:,None]+np.einsum('nfij,pj->nfpi',fk['R'],line)).reshape(len(ii),5,-1,3)
        projection=moving_projection(cam,nodes,ii,jacobian=True);base_uv=projection['uv']
        jac=projection['pixel_jac_nodes'].sum(3)/ref.binding.ratio
        valid=np.column_stack((has[ii],np.repeat(shoe_seen[ii],2,axis=1)))
        # Same interior exposures, landmarks and image weights in every comparison.
        core=(tm>=max(core0,starts.max())-1e-7)&(tm<=min(core1,ends.min())+1e-7)
        weights=valid[core];jc=jac[core];ccm=center[core];times=tm[core];origin=times.mean()
        tc=times-origin;design=np.concatenate((jc[:,:,:,:2],jc[:,:,:,:2]*tc[:,None,None,None]),-1)
        A=design[weights].reshape(-1,4);pinv=np.linalg.pinv(A);rows=[]
        for a in starts:
            ia=np.searchsorted(tt,a)
            for b in ends:
                ib=np.searchsorted(tt,b);duration=b-a;sa=int(clearance[ia].argmin());sb=int(clearance[ib].argmin())
                z0=com[ia,2]-clearance[ia,sa];zf=com[ib,2]-clearance[ib,sb]
                vz=(zf-z0)/duration+.5*9.81*duration
                def ballistic_z(t):return z0+vz*(t-a)-.5*9.81*(t-a)**2
                inside=tt[ia:ib+1];dz=ballistic_z(inside)-com[ia:ib+1,2]
                floor=(clearance[ia:ib+1]+dz[:,None]).min()
                # Exact endpoints; interior penetration is evaluated at 400 Hz plus the requested subframe time.
                if floor<-.0005:continue
                dzc=ballistic_z(times)-ccm[:,2]
                rhs=np.einsum('njxy,ny->njx',jc[:,:,:,:2],ccm[:,:2])-jc[:,:,:,2]*dzc[:,None,None]
                params=pinv@rhs[weights].ravel()
                horizontal=params[:2]+tc[:,None]*params[2:]
                shift=np.column_stack((horizontal-ccm[:,:2],dzc));im=np.einsum('njxy,ny->njx',jc,shift)
                approx=float(np.sqrt((im[weights]**2).sum(-1).mean()))
                rows.append(dict(takeoff_s=round(float(a),3),landing_s=round(float(b),3),takeoff_side=['左','右'][sa],landing_side=['左','右'][sb],
                    height_cm=float((vz**2/(2*9.81))*100),distance_m=float(np.linalg.norm(params[2:])*duration),flight_s=float(duration),
                    min_clearance_mm=float(floor*1000),core_rms_translation_px=approx,xy_at_origin=params[:2].tolist(),vxy=params[2:].tolist(),vz=float(vz),z0=float(z0)))
        rows.sort(key=lambda r:r['core_rms_translation_px']);candidates=rows[:12]
        if name=='3F':candidates+=sorted([r for r in rows if r['takeoff_s']==48.196],key=lambda r:r['core_rms_translation_px'])[:4]
        if name=='3F':candidates+=sorted([r for r in rows if r['takeoff_s']==48.196 and r['landing_s']<=48.80],key=lambda r:r['core_rms_translation_px'])[:2]
        for r in candidates:
            if 'native_core_rms_translation_px' in r:continue
            tn2=tn[core]+clock[0];dt=tn2-r['takeoff_s'];xy=np.asarray(r['xy_at_origin'])+(tn2-origin)[...,None]*r['vxy']
            vertical=r['z0']+r['vz']*dt-.5*9.81*dt**2
            translation=(np.concatenate([xy,vertical[...,None]],axis=-1)-cc(tn2))/ref.binding.ratio
            new=moving_projection(cam,nodes[core]+translation[:,:,None],ii[core])['uv']
            r['native_core_rms_translation_px']=float(np.sqrt(((new-base_uv[core])[weights]**2).sum(-1).mean()))
            r['native_body_residual_px']=stat(np.linalg.norm(new[:,:17]-det[ii[core]],axis=-1)[has[ii[core]]])
            edge=(tm>=r['takeoff_s']-1e-7)&(tm<=r['landing_s']+1e-7)&((tm<=r['takeoff_s']+.06)|(tm>=r['landing_s']-.06))
            te=tn[edge]+clock[0];dt=te-r['takeoff_s'];xy=np.asarray(r['xy_at_origin'])+(te-origin)[...,None]*r['vxy']
            dz=r['z0']+r['vz']*dt-.5*9.81*dt**2
            move=(np.concatenate([xy,dz[...,None]],axis=-1)-cc(te))/ref.binding.ratio
            images=moving_projection(cam,nodes[edge]+move[:,:,None],ii[edge])['uv']
            r['boundary_body_residual_px']=stat(np.linalg.norm(images[:,:17]-det[ii[edge]],axis=-1)[has[ii[edge]]])
            metal=moving_projection(cam,steel_nodes[edge]+move[:,:,None],ii[edge])['uv'].reshape(edge.sum(),2,len(line),2)
            segment=metal[:,:,1:]-metal[:,:,:-1];off=rawsteel[edge,:,:,None]-metal[:,:,None,:-1]
            alpha=np.clip((off*segment[:,:,None]).sum(-1)/np.maximum((segment**2).sum(-1)[:,:,None],.001),0,1)
            r['boundary_material_point_to_runner_px']=stat(np.sqrt(((off-segment[:,:,None]*alpha[...,None])**2).sum(-1).min(-1)))
        exact=sorted([r for r in rows if 'native_core_rms_translation_px' in r],key=lambda r:r['native_core_rms_translation_px'])
        requested=next((r for r in exact if r['takeoff_s']==48.196),None)
        allresults[name]=dict(windows=bounds.tolist(),total=int(len(starts)*len(ends)),geometrically_feasible=len(rows),best=exact[0] if exact else None,
            at_user_suggested_takeoff=requested,
            suggested_takeoff_landing_by_4880=next((r for r in exact if r['takeoff_s']==48.196 and r['landing_s']<=48.80),None),
            top_native_checks=exact,feasible_hypotheses=rows)
    write(WORK/'ballistic_contact_profiles.json',dict(native_candidate=digest(root/'candidate.npz'),method=digest(__file__),
        interpretation='Conditional fixed-articulation experiment: both endpoints have zero lowest steel; interior cannot penetrate more than 0.5 mm on 400 Hz sampling; COM has constant horizontal velocity and acceleration -9.81 vertically. Horizontal path minimizes image displacement in identical common flight-interior source pixels. Top profiles are checked with exact moving-row projection. No independent touchdown, reaction force or statistical confidence.',jumps=allresults))
if __name__=='__main__':run()
