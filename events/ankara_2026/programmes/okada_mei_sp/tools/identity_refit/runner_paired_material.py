"""Agree independently detected original line segments with the two mounted-material image searches."""
import numpy as np
from runner_image_review import ROOT,OBS,read_json,digest,write

def run():
    with np.load(ROOT/'wide_fit.npz') as z:
        rail=z['rail'];wide=z['use'];pts=z['pts'];sole=z['sole']
    with np.load(ROOT/'separated_steel.npz') as z:outer=z['rail'];sep=z['use']
    with np.load(ROOT/'raw_lines.npz') as z:
        lines=z['segments'];quality=z['scores'];over=z['overlap']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        visible=z['visible']&(z['role']==1);shots=z['shot_ids']
    with np.load(ROOT/'dense_material_flow.npz') as z:flow=dict(z)
    n=len(pts);records=[];automatic={}
    for i,f in zip(*np.where(visible & (over[:,None]<.14))):
        choices=[]
        for h in range(3):
            seg=lines[i,f,h];qual=quality[i,f,h]
            if not np.isfinite(seg).all() or qual[2]<3:continue
            vec=seg[1]-seg[0];span=np.linalg.norm(vec);axis=vec/max(.1,span)
            if span<7:continue
            normal=axis[::-1]*[-1,1]
            for curve,ok,mode in [(rail[i,f],wide[i,f],0),(outer[i,f],sep[i,f],1)]:
                if not ok:continue
                length=np.linalg.norm(curve[-1]-curve[0])
                if length<15 or span<max(8.,length*.18):continue
                tangent=(curve[-2]-curve[1]);tangent=tangent/max(.1,np.linalg.norm(tangent))
                if abs(tangent@axis)<.93:continue
                mid=seg.mean(0);dd=curve-mid;proj=dd@axis
                if proj.min()>-.23*span or proj.max()<.23*span:continue
                q=np.argsort(proj); distances=np.interp(np.linspace(-.32,.32,5)*span,proj[q],dd[q]@normal)
                err=np.mean(abs(distances));tol=min(6.5,max(2.3,.065*length))
                if err>tol:continue
                cost=err/tol+3*(1-abs(tangent@axis))-.27*min(1.,span/length)-.1*min(1.,qual[2]/15)
                choices.append((cost,mode,h,curve,seg,span,length))
        if choices:
            _,mode,h,curve,seg,span,length=min(choices,key=lambda x:x[0])
            # Fit only the original detector segment. The two raw blade ends can be outside
            # that visible portion. The mounted template supplies direction and a lower bound
            # on support length but cannot produce a photosourced endpoint.
            u=np.linspace(.05,.95,7)[:,None];p=seg[0]*(1-u)+seg[1]*u
            automatic[i,f]=(p,length,mode)
    # Temporal confirmation in a boot-centred coordinate system. Only compare within a shot.
    matched=0
    for (i,f),(p,length,mode) in automatic.items():
        center=p.mean(0);line=p[-1]-p[0];theta=line/max(.01,np.linalg.norm(line))
        keep=False
        for j in (i-1,i+1):
            if (j,f) not in automatic or shots[j]!=shots[i]:continue
            other,_,_=automatic[j,f];v=other[-1]-other[0];v/=max(.01,np.linalg.norm(v))
            loc=(other.mean(0)-rail[j,f].mean(0))-(center-rail[i,f].mean(0))
            if abs(v@theta)>.93:
                normal=np.array([-theta[1],theta[0]])
                if abs(loc@normal)<max(3.,length*.07):
                    keep=True;break
        if keep:
            records.append((i,f,p,.84,'paired_original_edge'));matched+=1
    indexed={(i,f):p for i,f,p,_,_ in records}
    for i,f,p,w,role in zip(flow['ix'],flow['foot'],flow['xy'],flow['weight'],flow['role']):
        p=p[np.isfinite(p).all(1)]
        if role=='original_reading':
            records.append((i,f,p,2*w,'native_review'));continue
        other=indexed.get((i,f))
        if other is not None:continue
        # A proposed outer edge on the upper shoe side of the separate sole and
        # runner assembly cannot identify steel. Check perpendicular separation.
        if not wide[i,f] or not len(p):continue
        curve=rail[i,f];axis=curve[-2]-curve[1];axis=axis/max(.1,np.linalg.norm(axis))
        norm=np.array([-axis[1],axis[0]]);diff=abs((p.mean(0)-curve.mean(0))@norm)
        if diff<max(3.,.07*np.linalg.norm(curve[-1]-curve[0])):
            records.append((i,f,p,.72*w,'corroborated_flow'))
    xyz=np.full((len(records),12,2),np.nan,'f4')
    for k,(_,_,p,_,_) in enumerate(records):xyz[k,:len(p)]=p
    np.savez_compressed(ROOT/'paired_native_edges.npz',ix=[r[0] for r in records],foot=[r[1] for r in records],xy=xyz,
        weight=[r[3] for r in records],role=[r[4] for r in records],pts=pts)
    print('pairs',matched,'rows',len(records),'distinct',len(set((i,f) for i,f,*_ in records)),flush=True)
if __name__=='__main__':
    import sys,subprocess,os
    from pathlib import Path
    if len(sys.argv)==1:
        run()
    else:
        branch=int(sys.argv[1])
        suffix='' if branch==0 else '_alt'+str(branch)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        stage=sys.argv[2] if len(sys.argv)>2 else 'paired'
        sequence=[('runner_ground_ik.py',['material_'+stage,str(branch)]),('runner_axial_fit.py',[suffix,stage])]
        if stage!='observed':sequence.insert(0,('runner_material_ik.py',[suffix,stage]))
        for script,args in sequence:
            subprocess.run([sys.executable,'-u',str(Path(__file__).with_name(script)),*args],env=env,check=True)
