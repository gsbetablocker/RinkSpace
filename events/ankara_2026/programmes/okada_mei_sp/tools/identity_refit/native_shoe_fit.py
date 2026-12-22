"""Fit attached legs to native boot/steel silhouettes and close their ice contacts."""
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import diags,eye,block_diag,kron
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
import review_single_motion as raster
from refine_programme_motion import WORK,bind,prepared,absolute_reference,curve_metadata,save,digest,write,LEG,BladeTrajectory,JointRotationDetail,AbsoluteMotionCurve,authored_bases,solve_leg
from runner_leg_contact import leg_geometry,unit


BASE=WORK/'native_motion'
OUT=WORK/'final_motion'
OBS=WORK/'measured_shell_steps.npz'


def align(mask,points):
    contours=cv2.findContours(mask.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    if not contours or not len(points):return None
    contour=np.concatenate(contours)[:,0].astype(float)
    return cKDTree(contour),contour,points


def screen_vector(factors):
    # Fit one image displacement to both measured materials. It will be mapped
    # to an articulated 3D leg update by the calibrated camera.
    delta=np.zeros(2)
    for _ in range(10):
        numerator=np.zeros(2);denominator=.025
        for factor,weight in factors:
            if factor is None:continue
            tree,curve,points=factor
            length,which=tree.query(points-delta)
            residual=points-curve[which]-delta
            # Account for both ordinary pixels and the measured outer tail.
            q=np.percentile(length,70)
            w=(1+.65*(length>q))/np.sqrt(1+(length/9)**2)
            w*=weight/max(1,len(w))
            numerator+=(residual*w[:,None]).sum(0);denominator+=w.sum()
        inc=(numerator-.025*delta)/denominator
        delta+=inc
        if np.linalg.norm(inc)<.035:break
    return delta


def measure(span):
    a,b=span
    shift=np.zeros((b-a,2,2));seen=np.zeros((b-a,2))
    for ii in np.array_split(np.arange(a,b),(b-a+3)//4):
        for i,mask in zip(ii,raster.renderer.masks(ii)):
            for donor,f in enumerate(raster.physical[i]):
                if f<0:continue
                points=raster.points[i,donor,raster.usable[i,donor]]
                rail=raster.steel[i,f];rail=rail[np.isfinite(rail).all(-1)]
                shell=align((mask==2+f)|(mask==4+f),points) if len(points)>=8 else None
                line=align(mask==4+f,rail)
                if shell is None and line is None:continue
                shift[i-a,f]=screen_vector([(shell,1.),(line,2.5)])
                seen[i-a,f]=1 if shell is not None else .55
    return shift,seen


def observations():
    src=WORK/'programme_fit'
    # The upper-limb refinement and selection of the knee bend plane preserve
    # shoe transforms at exposure centres. Use the registered original raster.
    if OBS.exists():
        with np.load(OBS) as z:
            if str(z['candidate'])==digest(src/'candidate.npz'):return z['shift'],z['seen']
    with np.load(src/'modes.npz') as z:n=len(z['pts'])
    spans=[(i,min(i+112,n)) for i in range(0,n,112)]
    with ProcessPoolExecutor(max_workers=4,initializer=raster.start_worker,initargs=(src,)) as pool:
        values=list(pool.map(measure,spans))
    shift,seen=map(np.concatenate,zip(*values))
    np.savez_compressed(OBS,candidate=digest(src/'candidate.npz'),shift=shift,seen=seen)
    return shift,seen


def fit(ref,cam,q,mode,shift,seen):
    b=BladeTrajectory(BASE/'trajectory.npz');src=mode['pts']/12800.
    on=mode['conditional_foot'].copy();on[src<=23.96]=True
    n=len(src);jac=[]
    for ii in np.array_split(np.arange(n),64):
        origins=b(src[ii])['origin_m']
        jac.append(cam.with_jacobian(origins/b.ratio,ii)[1]/b.ratio)
    J=np.concatenate(jac)
    positions=[]
    D=diags([np.ones(n-1),-np.ones(n-1)],[0,1],shape=(n-1,n))
    D2=diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n))
    for f in range(2):
        A=J[:,f].copy()
        A[on[:,f],:,2]=0
        # Preserve depths along the camera ray and coherent world velocity
        # through changes of shot. The steel may slide along the ice.
        g=A.transpose(0,2,1)@A
        normal=block_diag(g*seen[:,f,None,None],format='csr')+kron(eye(n)*35**2+D.T@D*180**2+D2.T@D2*245**2,eye(3))
        rhs=(A.transpose(0,2,1)@(shift[:,f]*seen[:,f,None])[...,None]).ravel()
        x=spsolve(normal.tocsc(),rhs).reshape(n,3)
        x[on[:,f],2]=0
        x*=np.minimum(1,.08/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-10))
        positions.append(x)
    adjust=CubicSpline(src,np.stack(positions,1),axis=0,bc_type='natural')
    times=q.detail.seconds.copy();vectors=q.detail.vectors.copy();axis=authored_bases(ref.body.J)[:2,:,0]
    t=np.clip(times+b.source_origin,*src[[0,-1]])
    for ii in np.array_split(np.arange(len(t)),(len(t)+511)//512):
        shift=adjust(t[ii]);low=b(t[ii])['lowest_steel_m'][:,:,2]
        kk=np.clip(np.searchsorted(src,t[ii],'right')-1,0,len(src)-1);jj=np.minimum(kk+1,len(src)-1)
        stable=on[kk]&on[jj]
        height=np.where(stable,0,np.maximum(0,low+shift[:,:,2]))
        shift[:,:,2]=0
        h,k,a=leg_geometry(b,t[ii])[0];axis_world=unit(a-h)
        pole=unit((k-h)-axis_world*((k-h)*axis_world).sum(-1,keepdims=True))
        add=solve_leg(b,t[ii],height,np.ones(len(ii),bool),shift,axis,bend_pole=pole)[0]
        vectors[ii]=(Rotation.from_rotvec(vectors[ii].reshape(-1,3))*Rotation.from_rotvec(add.reshape(-1,3))).as_rotvec().reshape(len(ii),6,3)
    return AbsoluteMotionCurve(q.knots,q.position_controls,q.rotation_controls,q.edge_reference_quaternion,q.axial_rotation,JointRotationDetail(LEG,times,vectors))


def main():
    shift,seen=observations()
    OUT.mkdir(exist_ok=True)
    ref,cam,_,doc,packet=bind(prepared,BASE/'source.json',BASE/'candidate.npz')
    with np.load(BASE/'modes.npz') as z:mode=dict(z)
    q=fit(ref,cam,ref.absolute_curve,mode,shift,seen)
    from refine_programme_motion import ice,arms
    q,levels=ice(ref,q,mode,smooth_planes=False)
    with np.load(WORK/'programme_fit/result.npz') as source:
        q,upper=arms(ref,cam,q,source,recover=True)
    report=json.loads((BASE/'fit_summary.json').read_text(encoding='utf8'))
    report.update(silhouette_parent=digest(BASE/'candidate.npz'),native_silhouette_factor=digest(__file__),
                  source_shell_rows=int(seen.astype(bool).sum()),final_ice_subdivision=levels,final_upper_native_px=upper)
    doc['single_programme_joint_trajectory']=report
    write(OUT/'source.json',doc)
    save(OUT,'candidate.npz',packet|curve_metadata(q),q,absolute_reference(ref,q),report)
    with np.load(BASE/'trajectory.npz') as z:compact=dict(z)
    compact.update(detail_vectors=q.detail.vectors,detail_seconds=q.detail.seconds,candidate_sha256=digest(OUT/'candidate.npz'))
    np.savez_compressed(OUT/'trajectory.npz',**compact)
    shutil.copyfile(BASE/'modes.npz',OUT/'modes.npz')
    write(OUT/'fit_summary.json',report)


def close_selected_contacts():
    from fit_single_motion import contact_projection
    from refine_programme_motion import ice
    folder=WORK/'skating_motion'
    folder.mkdir(exist_ok=True)
    ref,cam,_,doc,packet=bind(prepared,OUT/'source.json',OUT/'candidate.npz')
    with np.load(OUT/'modes.npz') as z:mode=dict(z)
    report=json.loads((OUT/'fit_summary.json').read_text(encoding='utf8'))
    prior=mode['conditional_foot'].copy()
    mode['conditional_foot']=(mode['decision'][:,None]&np.array([1,2]))>0
    assert np.all(mode['conditional_foot'][mode['pts']/12800<=23.96])
    existing=folder/'fit_summary.json'
    prior_report=json.loads(existing.read_text(encoding='utf8')) if existing.exists() else {}
    if (prior_report.get('selected_support_complete') and prior_report.get('contact_parent')==digest(OUT/'candidate.npz')
            and 'backbend_source_association' not in prior_report):
        ref,cam,_,_,_=bind(prepared,folder/'source.json',folder/'candidate.npz')
        q=ref.absolute_curve;subdivision=prior_report['selected_contact_subdivision']
    else:
        q=contact_projection(ref,ref.absolute_curve,mode,report['joint']['stature_ratio'],preserve_bend=True)
        q,subdivision=ice(ref,q,mode,smooth_planes=False,check_solids=True)
    from refine_programme_motion import arms
    with np.load(WORK/'programme_fit/result.npz') as source:
        q,sleeve=arms(ref,cam,q,source,sleeve=True)
    report.update(selected_support_complete=True,additional_support_foot_exposures=int((mode['conditional_foot']&~prior).sum()),
                  contact_parent=digest(OUT/'candidate.npz'),selected_contact_subdivision=subdivision,
                  backbend_source_association=sleeve[-1])
    doc['single_programme_joint_trajectory']=report
    write(folder/'source.json',doc)
    save(folder,'candidate.npz',packet|curve_metadata(q),q,absolute_reference(ref,q),report)
    with np.load(OUT/'trajectory.npz') as z:compact=dict(z)
    compact.update(position=q.position_controls,detail_vectors=q.detail.vectors,detail_seconds=q.detail.seconds,candidate_sha256=digest(folder/'candidate.npz'))
    np.savez_compressed(folder/'trajectory.npz',**compact)
    np.savez_compressed(folder/'modes.npz',**mode)
    write(folder/'fit_summary.json',report)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--close-selected-contacts',action='store_true')
    if parser.parse_args().close_selected_contacts:close_selected_contacts()
    else:main()
