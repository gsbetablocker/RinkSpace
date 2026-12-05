"""Estimate continuous spin angle by matching repeated postures in the original broadcast."""
import json
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import diags,coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from .programme_seed import read_binding,write_packet,log
from .action_clip_input import _official_frames,_sha256
from .programme_world_motion import ProgrammeMotion,quat_matrices,make_quat,evaluate_fk
from .programme_world_ik import unit


def measure(reg,out,path,events):
    rec,clock,offsets,names=read_binding(reg);f=ProgrammeMotion(path)
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:phase=z['phase'].copy()
    new=phase.copy();matches=[]
    prog=json.loads(events.read_text(encoding='utf8'));cv2.setNumThreads(1)
    for event in prog['rotations']:
        if event['kind']!='spin':continue
        lo,hi=event['range'];ii=np.flatnonzero((f.times>=lo)&(f.times<=hi)&np.isfinite(phase))
        m=len(ii);old=np.unwrap(phase[ii]);y=old.copy();features=[];shots=[]
        if np.any(np.diff(ii)!=1):raise ValueError('Disjoint source spin clock')
        for name,a,b in zip(names,offsets[:-1],offsets[1:]):
            group=ii[(ii>=a)&(ii<b)]
            if not len(group):continue
            with np.load(out/'subject_review'/(name+'_wide_mask.npz')) as z:
                rois,bits=z['roi'],z['mask_bits']
            for k,(pt,image) in zip(group,_official_frames(rec['source']['path'],clock[group])):
                r=rois[k-a];seg=np.unpackbits(bits[k-a],axis=1);v,u=np.nonzero(seg)
                if len(u)<5:features.append(np.zeros(3*36*36));shots.append(name);continue
                wh=np.array([u.max()-u.min(),v.max()-v.min()]);s=36/max(12,1.10*wh.max())
                centre=np.array([u.max()+u.min(),v.max()+v.min()])*.5
                src_scale=len(seg)/r[2];off=18-centre*s
                proj=np.array([[s,0,off[0]],[0,s,off[1]]])
                small=cv2.warpAffine(seg.astype('float32'),proj,(36,36))
                proj[:,:2]*=src_scale;proj[:,2]-=s*src_scale*r[:2]
                rgb=cv2.warpAffine(image,proj,(36,36)).astype('float32')
                light=rgb.mean(2)/255;warm=(rgb[:,:,2]-rgb[:,:,0])/90
                feature=np.stack((small*.68,small*(light-.38),small*warm*.75))
                features.append(feature.ravel());shots.append(name)
        x=np.asarray(features,dtype='float32');shots=np.asarray(shots)
        x/=np.linalg.norm(x,axis=1,keepdims=True).clip(1)
        appearance=np.maximum(0,1-x@x.T);rows=[];cols=[];conf=[]
        for k in range(m):
            difference=old-old[k]
            for loops in (1,2):
                turn=2*np.pi*loops
                search=np.flatnonzero((difference>turn-2.55)&(difference<turn+2.55)&(shots==shots[k])&(np.arange(m)>k+5))
                if len(search)<6:continue
                cost=appearance[k,search]+.020*((difference[search]-turn)/1.65)**2
                j=search[cost.argmin()];opposite=np.flatnonzero((difference>turn-4.0)&(difference<turn-2.5)&(shots==shots[k]))
                if not len(opposite):continue
                margin=np.median(appearance[k,opposite])-appearance[k,j]
                w=np.clip((margin-.012)/.11,0,1)*np.exp(-1.8*appearance[k,j])
                if w<.04:continue
                rows.append(k);cols.append(j);conf.append([w,turn])
        D2=diags([1.,-2.,1.],[0,1,2],shape=(m-2,m));D3=diags([-1.,3.,-3.,1.],[0,1,2,3],shape=(m-3,m))
        index=np.arange(len(rows));M=coo_matrix((np.r_[-np.ones(len(rows)),np.ones(len(rows))],(np.r_[index,index],np.r_[rows,cols])),shape=(len(rows),m)).tocsr()
        conf=np.asarray(conf);fixed=D2.T@D2/.009**2+D3.T@D3/.004**2
        for _ in range(10):
            anchor=1/.48**2/np.maximum(1,abs(y-old)/.34)
            phot=conf[:,0]/.14**2/np.maximum(1,abs(M@y-conf[:,1])/.30)
            y=spsolve((fixed+diags(anchor)+M.T@diags(phot)@M).tocsc(),anchor*old+M.T@(phot*conf[:,1]))
        new[ii]=y+phase[ii]-old
        matches.append(dict(source_seconds=[lo,hi],pairs=len(rows),median_same_view_phase_error_before_deg=float(np.median(abs(M@old-conf[:,1]))*180/np.pi),median_same_view_phase_error_after_deg=float(np.median(abs(M@y-conf[:,1]))*180/np.pi)))
    file=path.with_suffix('')/'source_spin_phase.npz'
    write_packet(file,pts=clock,phase=new,source_sha256=rec['source']['sha256'],parameter_sha256=_sha256(path))
    log(out,'source_repeat_spin_phase',measurements=matches,path=str(file))
    return new


def pose(reg,out,path,events,version):
    f=ProgrammeMotion(path);pack=f.packet
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:phases=dict(z)
    phases['phase']=measure(reg,out,path,events);phase=phases['phase'];p=pack['pelvis_world_m']
    old=quat_matrices(pack['local_quaternion']);new=old.copy()
    for e in json.loads(events.read_text(encoding='utf8'))['rotations']:
        if e['kind']!='spin':continue
        a,b=e['range'];ii=np.flatnonzero((f.times>=a)&(f.times<=b)&np.isfinite(phase))
        angle=phase[ii];frame=Rotation.from_rotvec(np.c_[0*angle,0*angle,angle]).as_matrix()
        q=make_quat(frame.transpose(0,2,1)@old[ii,0])
        target=frame@quat_matrices(unit(gaussian_filter1d(q,3.6,axis=0,mode='nearest')))
        change=Rotation.from_matrix(target@old[ii,0].transpose(0,2,1)).as_rotvec()
        taper=np.clip(np.minimum(f.times[ii]-a,b-f.times[ii])/.18,0,1)
        rr=Rotation.from_rotvec(change*taper[:,None]).as_matrix()
        new[ii,0]=rr@old[ii,0]
        # Preserve distal world bearings while updating the pelvis rotation.
        # A pelvis turn moves the hip sockets, then the two leg chains take up
        # this displacement while retaining their complete rigid skate poses.
        old_global=old[ii,0,None]@old[ii,1:4]
        new[ii,1:4]=new[ii,0,None].transpose(0,1,3,2)@old_global
    from .programme_world_fit import calibration
    from .programme_rail_refinement import end_pose
    from .programme_transport_stability import repair
    _,_,_,cam=calibration(reg);state=evaluate_fk(p,new,pack,pack['mount_local_m']);before=evaluate_fk(p,old,pack,pack['mount_local_m'])
    for foot in (0,1):
        correction=before[0][:,7+foot]-state[0][:,7+foot]
        ii=np.flatnonzero(np.linalg.norm(correction,axis=1)>1e-7)
        fixed=end_pose(f,p,state,foot,correction,np.zeros_like(p),cam)
        for k,rot in zip((1+foot,4+foot,7+foot),fixed):new[ii,k]=rot[ii]
    new=repair(p,new,pack,anatomy_only=True)
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(pack,local_quaternion=make_quat(new)))
    write_packet(path.parent/(version+'_phase.npz'),**phases)
    log(out,'image_clock_pelvis',path=str(dest),sha256=_sha256(dest))
    return dest
