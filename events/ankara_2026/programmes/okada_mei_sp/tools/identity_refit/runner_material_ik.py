"""Articulated image/contact refinement on continuous native controls for measured original material strips."""
import sys,numpy as np
from scipy.sparse import eye,diags
from scipy.sparse.linalg import splu
from scipy.ndimage import binary_dilation
from runner_ground_ik import cross_matrix,unit,positions,read_json,write,digest,WORK,ROOT,OBS,prepared,bind
from runner_ground_ik import AbsoluteMotionCurve,_exp,absolute_reference,authored_bases,fk_state,batch_features,save
from motion_overlay import moving_projection
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory

def observations(n,source='dense_material_flow.npz'):
    xy=np.zeros((n,2,24,2));weight=np.zeros((n,2,24))
    with np.load(ROOT/source) as z:
        ix=z['ix'];foot=z['foot'];raw=z['xy'];w=z['weight'];role=z['role']
    for k in np.argsort(-w,kind='stable'):
        i,f=ix[k],foot[k];used=np.count_nonzero(weight[i,f]);p=raw[k];p=p[np.isfinite(p).all(1)];m=min(len(p),24-used)
        # Keep independent source readings ahead of template matches on the same foot.
        if used and weight[i,f,0]>=.75 and w[k]<.45:continue
        xy[i,f,used:used+m]=p[:m];weight[i,f,used:used+m]=w[k]
    return xy,weight

def run(suffix='',stage='native'):
    guided=stage=='guided';shell_fit=stage in ('shell','guided');paired=stage in ('paired','shell','guided')
    source='paired_native_edges.npz' if paired else 'dense_material_flow.npz'
    parent=WORK/(('skating_observed' if guided else 'skating_paired' if shell_fit else 'skating_native' if paired else 'skating_separated')+suffix);dest=WORK/('material_'+stage+suffix)
    dest.mkdir(exist_ok=True)
    ref,cam,_,doc,packet=bind(prepared,parent/'source.json',parent/'candidate.npz')
    with np.load(parent/'modes.npz') as z:modes=dict(z)
    pts=modes['pts'];t=pts/12800;orig=t[0];fixed=modes['conditional_foot'].copy()
    fixed[t<=23.96]=True
    raw,weights=observations(len(t),source);use=weights.any((1,2))
    if shell_fit:
        from runner_shell_bounds import shell_vertices,shell_rows
        with np.load(ROOT/'original_boot_envelopes.npz') as z:
            np.testing.assert_array_equal(pts,z['pts']);shell_target=z['height'];shell_weight=z['weight']
        use|=shell_weight.any((1,2))
    if guided:
        with np.load(ROOT/'native_view_hypotheses.npz') as z:
            guides=z['uv'];guide_weight=z['weight'];guide_local=z['local']
        with np.load(ROOT/'observed_collar_cap.npz') as z:
            collar_target=np.nan_to_num(z['cuff']);collar_weight=z['weight']
    # A Gaussian pose correction moves the boot and calf together; keep all other control
    # supports fixed, including the registered opening and any excluded source windows.
    base=ref.absolute_curve;q=base;B=base.basis_sparse(t-orig).tocsr();n=B.shape[1]
    locked=(t<23.985)|modes['excluded']
    if paired:
        with np.load(OBS/'shoe_occlusion_source.npz') as z:shots=z['shot_ids']
        locked|=binary_dilation(np.r_[False,shots[1:]!=shots[:-1]],iterations=1)
    lock=np.unique(B[locked].indices);mov=np.setdiff1d(np.unique(B[use].indices),lock)
    BF=B[:,mov];D=diags([1,-2,1],[0,1,2],shape=(n-2,n)).tocsr()[:,mov]
    target=(weights.max((1,2))+.08)**1.2
    if shell_fit:target=np.maximum(target,shell_weight.max((1,2))*.65)
    WB=BF.multiply(target[:,None]);solve=splu((BF.T@WB+.044*D.T@D+eye(len(mov))*.006).tocsc())
    ids=np.flatnonzero(binary_dilation(use,iterations=2)&(t>23.96))
    p=ref.binding.packet();edge=p['edges'][:,::5].reshape(-1,3);nside=len(edge)//2
    geo=p['parameters'];shell=p['upper'];ring=shell[np.unique(p['collar'])].mean(0)
    xyz=np.vstack([edge,ring,[0,0,geo.rear_mount_height_m],[geo.sole_length_m,0,geo.front_mount_height_m]])
    orig_count=len(xyz)
    if shell_fit:
        soft,hard=shell_vertices(p)
        xyz=np.vstack([xyz,soft,hard])
    shell_end=len(xyz)
    if guided:xyz=np.vstack([xyz,guide_local])
    ratio=ref.binding.ratio;axes=authored_bases(ref.body.J)[:2,:,0];metrics=[]
    def features(curve,ii):
        arm=absolute_reference(ref,curve);tt=arm.times[ii,None]+cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)
        fk=fk_state(arm,arm.at(tt.ravel()),np.zeros((tt.size,69)))
        rr,oo=fk['R'],fk['O'];allp=oo[:,:,None]+np.einsum('nfij,vj->nfvi',rr,xyz)
        if shell_fit:
            alpha=arm.binding.deformation(fk['native'],fk['frames'],skate_relative_R=fk['skate_relative_R'])
            upper=arm.binding.deform(soft,alpha)
            allp[:,:,orig_count:orig_count+len(soft)]=oo[:,:,None]+np.einsum('nfij,nfvj->nfvi',rr,upper)
        uv=moving_projection(cam,allp.reshape(len(ii),5,-1,3),ii)['uv'].reshape(len(ii),2,len(xyz),2)
        idx=np.arange(len(ii))*5+2;world=fk['native_world'][idx]*ratio
        r=(fk['Q'][idx,None]@fk['frames'][idx]);rr=rr[idx];oo=oo[idx];point=allp[idx]*ratio
        z=batch_features(arm.binding,rr,oo);sel=np.flatnonzero(np.isin(z['semantics'],['runner','toe_pick']))
        j=sel[z['height'][:,:,sel].argmin(-1)]
        local=z['local_point'][np.arange(len(ii))[:,None],np.arange(2),j]
        low=(oo+np.einsum('nfij,nfj->nfi',rr,local))*ratio
        return world,r,point,uv,low
    baseline={}
    for a in range(0,len(ids),64):
        ii=ids[a:a+64];baseline[a]=features(base,ii)
    for it in range(16):
        delta=np.zeros((len(t),17));res=[];strong=[]
        for a in range(0,len(ids),64):
            ii=ids[a:a+64];nn=len(ii);w,r,point,uv,low=baseline[a] if it==0 else features(q,ii)
            w0,_,_,uv0,_=baseline[a]
            # Jacobians in actual camera pixels per metre. Residuals always use the full native
            # rolling projection above. Only the Jacobian uses the local midpoint camera.
            center=cam.midpoint['values'][ii,13:16]*cam.scale*ratio;R=cam.midpoint['values'][ii,4:13].reshape(nn,3,3)
            fx=cam.midpoint['values'][ii,16];fy=cam.midpoint['values'][ii,17]
            def camera(P):
                ray=np.einsum('nij,nmj->nmi',R,P-center[:,None]);z=ray[:,:,2].clip(.005)
                return np.stack([fx[:,None,None]/z[:,:,None]*(R[:,None,0]-ray[:,:,0,None]/z[:,:,None]*R[:,None,2]),
                    fy[:,None,None]/z[:,:,None]*(R[:,None,1]-ray[:,:,1,None]/z[:,:,None]*R[:,None,2])],axis=2)
            reg=np.array([32.,32.,45.]+[13.,13.,13.,13.,7.,7.,7.]*2)
            lhs=np.broadcast_to(np.diag(reg*reg),(nn,17,17)).copy();rhs=np.zeros((nn,17))
            def add(J,y,weight):
                sw=J*np.broadcast_to(weight,y.shape)[...,None];rhs[:]+=np.einsum('nrd,nr->nd',sw,y);lhs[:]+=J.transpose(0,2,1)@sw
            root=np.zeros((nn,3,17));root[:,:,:3]=np.eye(3)
            def keep(J,X,Y,weight):
                C=camera(X[:,None])[:,0]
                add(C@J,np.einsum('nij,nj->ni',C,Y-X),weight)
            keep(root,w[:,0],w0[:,0],2.5)
            for f in range(2):
                off=3+f*7;H=w[:,1+f];K=w[:,4+f];A=w[:,7+f];rh=r[:,1+f];rk=r[:,4+f];ra=r[:,7+f]
                axis=rk@axes[f];Jk=root.copy();Ja=root.copy()
                Jk[:,:,off:off+3]=-cross_matrix(K-H)@rh;Ja[:,:,off:off+3]=-cross_matrix(A-H)@rh
                Ja[:,:,off+3]=np.cross(axis,A-K)
                keep(Jk,K,w0[:,4+f],1.9);keep(Ja,A,w0[:,7+f],.78)
                def jac(P):
                    size=P.shape[1];out=np.broadcast_to(Ja[:,None],(nn,size,3,17)).copy()
                    out[:,:,:,off+4:off+7]=-cross_matrix((P-A[:,None]).reshape(-1,3)).reshape(nn,size,3,3)@ra[:,None]
                    return out
                # Each point on either running edge can serve a partial visible reading. Select
                # the nearest point along the segment and differentiate the connected rigid foot.
                ep=uv[:,f,:2*nside].reshape(nn,2,nside,2);ep0=ep[:,:,:-1].reshape(nn,-1,2);v=np.diff(ep,axis=2).reshape(nn,-1,2)
                uvref=raw[ii,f];ww=weights[ii,f];diff=uvref[:,:,None]-ep0[:,None]
                alpha=np.clip((diff*v[:,None]).sum(-1)/np.maximum(.01,(v*v).sum(-1))[:,None],0,1)
                miss=diff-alpha[...,None]*v[:,None];best=(miss**2).sum(-1).argmin(-1);ix0=np.arange(nn)[:,None];mk=np.arange(24)[None]
                residual=miss[ix0,mk,best];u=alpha[ix0,mk,best]
                wp=point[:,f,:2*nside].reshape(nn,2,nside,3);pa=wp[:,:,:-1].reshape(nn,-1,3);dv=np.diff(wp,axis=2).reshape(nn,-1,3)
                phys=pa[ix0,best]+u[...,None]*dv[ix0,best]
                J=camera(phys)@jac(phys)
                e=np.linalg.norm(residual,axis=2);res.extend(e[ww>0]);strong.extend(e[ww>=.75])
                # Per-foot scale independent of how often the same strip was retraced.
                weight=ww**2/np.maximum(1,ww.sum(1,keepdims=True))*(46 if paired else 22)/np.sqrt(1+(e/12)**2)
                add(J.reshape(nn,-1,17),residual.reshape(nn,-1),np.repeat(weight,2,axis=1))
                equipment=slice(orig_count-3,orig_count)
                other=uv[:,f,equipment];target_uv=uv0[:,f,equipment]
                J=camera(point[:,f,equipment])@jac(point[:,f,equipment])
                add(J.reshape(nn,-1,17),(target_uv-other).reshape(nn,-1),np.tile([1.4,1.4,.12,.12,.12,.12],(nn,1)))
                if shell_fit:
                    sm,sy,sw=shell_rows(uv[:,f,orig_count:shell_end],point[:,f,orig_count:shell_end],shell_target[ii,f],shell_weight[ii,f],len(soft),camera,jac)
                    add(sm,sy,sw)
                if guided:
                    native=point[:,f,shell_end:];Jy=camera(native)@jac(native)
                    d=guides[ii,f]-uv[:,f,shell_end:]
                    gw=guide_weight[ii,f,None]*7/(1+(np.linalg.norm(d,axis=-1)/23)**2)
                    add(Jy.reshape(nn,-1,17),d.reshape(nn,-1),np.repeat(gw,2,axis=1))
                    cp=point[:,f,orig_count-3:orig_count-2];Jc=camera(cp)@jac(cp)
                    dy=collar_target[ii,f]-uv[:,f,orig_count-3]
                    mag=np.linalg.norm(dy,axis=1);soft_band=np.maximum(0,1-2.5/np.maximum(.1,mag))
                    add(Jc[:,0],dy*soft_band[:,None],(collar_weight[ii,f]*3.4/(1+(mag/15)**2))[:,None])
                li=low[:,f];ground=fixed[ii,f];mask=ground|(li[:,2]<0)
                Jh=jac(li[:,None])[:,0,2:3];goal=np.where(ground,-li[:,2],np.maximum(0,-li[:,2]))
                add(Jh,goal[:,None],mask[:,None]*(7e6 if paired else 1.6e6))
            step=np.linalg.solve(lhs,rhs[:,:,None])[:,:,0]
            scale=np.maximum.reduce([np.ones(nn),np.linalg.norm(step[:,:3],axis=1)/.035,abs(step[:,3:]).max(1)/.095])
            delta[ii]=step/scale[:,None]
        c=np.zeros((n,17));c[mov]=solve.solve(WB.T@delta)*.82
        pos=q.position_controls+c[:,:3]/ratio;rot=q.rotation_controls.copy()
        for f in range(2):
            h,k,an=1+f,4+f,7+f;off=3+7*f;chain=rot[:,h]@rot[:,k]@rot[:,an]
            rot[:,h]=rot[:,h]@_exp(c[:,off:off+3]);rot[:,k]=rot[:,k]@_exp(c[:,off+3,None]*axes[f])
            rot[:,an]=(rot[:,h]@rot[:,k]).transpose(0,2,1)@chain@_exp(c[:,off+4:off+7])
        q=AbsoluteMotionCurve(base.knots,pos,rot,base.edge_reference_quaternion)
        metrics.append(dict(all=np.percentile(res,[50,95,99,100]).tolist(),direct=np.percentile(strong,[50,95,99,100]).tolist()))
        print('native material IK',it,metrics[-1],flush=True)
        if it>=6 and all(abs(metrics[-1]['direct'][k]-metrics[-2]['direct'][k])<.025 for k in [0,1,2]):break
    doc['native_material_constraints']=dict(method=digest(__file__),source=digest(ROOT/source),parent=digest(parent/'candidate.npz'),history=metrics)
    if shell_fit:
        doc['visible_original_boot_envelopes']=dict(source=digest(ROOT/'original_boot_envelopes.npz'),uses_image_mask=True,
            semantics='Visible boot upper through complete rigid assembly support planes on two temporally associated shoes. Occlusion boundaries discarded. Blade identity requires separate material readings.')
    if guided:doc['source_view_direction_fit']=dict(hypotheses=digest(ROOT/'native_view_hypotheses.npz'),cuff=digest(ROOT/'observed_collar_cap.npz'))
    write(dest/'source.json',doc)
    import json
    prov=json.loads(str(packet['joint_source_fit_json']));prov.pop('contact',None)
    prov.update(mode=dest.name,source_parent=digest(parent/'candidate.npz'),native_material_source=digest(ROOT/source))
    save(dest,'candidate.npz',packet,q,ref,prov)
    with np.load(parent/'trajectory.npz') as z:traj=dict(z)
    sel=[0,1,2,4,5,7,8];traj.update(position=q.position_controls,rotations=q.rotation_controls[:,sel],chart=q.edge_reference_quaternion[:,sel],candidate_sha256=digest(dest/'candidate.npz'))
    np.savez_compressed(dest/'trajectory.npz',**traj);np.savez_compressed(dest/'modes.npz',**modes)
if __name__=='__main__':run(*sys.argv[1:])
