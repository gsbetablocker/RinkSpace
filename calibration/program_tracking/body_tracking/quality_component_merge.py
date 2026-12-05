"""Compose independently audited, non-overlapping components without splicing a pose inside a correction."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.ndimage import maximum_filter1d
from .action_clip_input import _sha256
from .programme_seed import write_packet
from .programme_world_motion import align_quaternion_signs


def distances(a,b):return np.minimum(np.linalg.norm(a-b,axis=-1),np.linalg.norm(a+b,axis=-1))


def compose_joints(base,current,proposal,bones,mask):
    if base.shape!=current.shape or proposal.shape!=base.shape or mask.shape!=(len(base),):raise ValueError('Different joint control clock')
    q=proposal[:,bones];a=base[:,bones]
    if not np.isfinite(q).all() or np.max(abs(np.linalg.norm(q,axis=-1)-1))>1e-6:raise ValueError('Non-unit component')
    changed=distances(q,a).max(1)>1e-9
    # Require a quiet pair of controls at any accepted/rejected boundary, so the
    # source-time Hermite positions and both neighbouring knot derivatives compose.
    halo=maximum_filter1d(changed.astype(np.uint8),5,mode='nearest').astype(bool)
    cuts=np.flatnonzero(np.diff(mask.astype(int)))
    if np.any(halo[cuts]&halo[cuts+1]):raise ValueError('Window would cut a live control or its interpolating support')
    comp=halo&mask
    if np.any(distances(current[comp][:,bones],base[comp][:,bones])>1e-6):raise ValueError('Overlapping components would overwrite existing joint work (overlap)')
    changed&=mask;out=current.copy();where=np.ix_(np.flatnonzero(changed),bones);v=proposal[where];out[where]=np.where((out[where]*v).sum(2,keepdims=True)<0,-v,v)
    return align_quaternion_signs(out),changed


def read(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)


def merge(base,assembled,out,*,flight=None,window=(),face=None,receipt=None):
    parent=read(base);p=read(assembled);h=_sha256(base);ticks=parent['pts'];q0=parent['local_quaternion'];q=p['local_quaternion'];extra={};attached={}
    if str(p.get('quality_baseline_sha256',''))!=h:raise ValueError('Assembly is not bound to the designated parent')
    if out.exists() or (receipt and receipt.exists()):raise FileExistsError('Never overwrite a reviewed component or receipt')
    if not (flight or face):raise ValueError('Specify at least one verified optional component')
    t=ticks*float(parent['time_base'][0])/parent['time_base'][1]
    for name,path,bones in [('flight',flight,[1,2,4,5,7,8]),('face',face,[22])]:
        if not path:continue
        s=read(path);nq=s['local_quaternion']
        for field in parent:
            if field!='local_quaternion' and (field not in s or not np.array_equal(s[field],parent[field])):raise ValueError('Different component parent: '+field)
        other=np.setdiff1d(np.arange(q0.shape[1]),bones)
        if distances(nq[:,other],q0[:,other]).max()>2e-6:raise ValueError('Changed unowned joints: '+name)
        if name=='flight':
            if not window:raise ValueError('Flight acceptance requires a measured window')
            mask=np.zeros(len(t),bool)
            for a,b in window:
                if not t[0]<=a<b<=t[-1]:raise ValueError('Invalid flight scope')
                mask|=(t>=a-1e-10)&(t<=b+1e-10)
        else:
            if np.isin(parent['mass_ids'],bones).any() or np.isin(parent['parents'][1:],bones).any():raise ValueError('Jaw is not an independent massless leaf')
            mask=np.ones(len(t),bool)
        q,changed=compose_joints(q0,q,nq,bones,mask);extra['quality_'+name+'_component_sha256']=_sha256(path)
        for field in s.keys()-parent.keys():
            if name=='face' and (field.startswith(('quality_face','jaw_photo','filmed_jaw')) or field=='face_local_R_mid'):
                extra[field]=s[field]
        attached[name]=dict(path=str(path),sha256=_sha256(path),changed_native_count=int(changed.sum()),first_last_changed_pts=ticks[np.flatnonzero(changed)[[0,-1]]].tolist() if changed.any() else [],accepted_windows=list(window) if name=='flight' else None)
    extra['quality_assembly_sha256']=_sha256(assembled);write_packet(out,**dict(p,local_quaternion=q,**extra))
    phase=base.with_name(base.stem+'_phase.npz');newphase=out.with_name(out.stem+'_phase.npz')
    if phase.is_file():
        if newphase.exists():raise FileExistsError(newphase)
        shutil.copyfile(phase,newphase)
    if receipt:
        with receipt.open('x',encoding='utf8') as f:json.dump(dict(candidate=str(out),sha256=_sha256(out),parent=h,assembled=_sha256(assembled),attached=attached,phase_sha256=_sha256(newphase) if newphase.is_file() else None),f,indent=2)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('base','assembled','out'):parser.add_argument(key,type=Path)
    for key in ('flight','face','receipt'):parser.add_argument('--'+key,type=Path)
    parser.add_argument('--window',nargs=2,action='append',type=float,default=[])
    merge(**vars(parser.parse_args()))
