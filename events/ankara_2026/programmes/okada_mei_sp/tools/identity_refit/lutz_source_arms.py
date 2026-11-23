"""Fit the Lutz arm closure to original pixels with explicit hand/trunk clearance."""
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from calibration.program_tracking.body_tracking.programme_anatomy import skin_assignment
from calibration.program_tracking.body_tracking.rebuild_exposure_body import moving_projection
from whole_pose_audit import BASE,OUT,SurfaceAudit,log
from whole_pose_repair import E,save,farthest
from whole_pose_source import baseline,taper
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK,read_json,digest
from visual_body_controls import T,Projection,rotate
import review_single_motion as video


def run():
    src=OUT/'motion';dest=OUT/'reviewed';m=ProgrammeMotion(src);proj=Projection(m)
    t=m.pts/12800.;ids=np.flatnonzero((t>=116.64)&(t<=119.04));tz=t[ids];n=len(ids)
    feather=np.clip(np.minimum(tz-tz[0],tz[-1]-tz)/.10,0,1);feather=feather**2*(3-2*feather)
    with np.load(src/'candidate.npz') as z:
        start=z['csk_anatomy_controls'];bones=z['csk_anatomy_bones'];pelvis={k[4:]:z[k] for k in ('csk_pelvis_seconds','csk_pelvis_offset_m')}
    with np.load(OUT/'motion_scan.npz') as z:packet=dict(z)
    with np.load(BASE/'result.npz') as z:
        par_uv=z['COCO_uv'][ids];orig=z['local_R_mid'][ids]
    with np.load(src/'result.npz') as z:
        J=z['native22_world_mid'][ids];G=z['native_body_FK_world_R_mid'][ids];CO=z['COCO_world_mid'][ids];UV=z['COCO_uv'][ids]
    with np.load(WORK/'visible_programme/wholebody133.npz') as z:det=z['raw'][ids,:17]
    observed=baseline()
    mesh=m.ref.binding.surface;labels=skin_assignment(mesh)
    groups=([18],[19],[20],[21])
    pick=[farthest(mesh.shaped,np.flatnonzero(np.isin(labels,grp)),18) for grp in groups]
    i_trunk=np.flatnonzero(np.isin(labels,[0,3,6,9,12,15]));who=[18,19,20,21]
    local=[];anchors=[];normals=[]
    for block in np.array_split(np.arange(n),12):
        q=m(tz[block],surface=True);skin=q['body_vertices_m']
        for k,v in enumerate(skin):
            i=block[k];pts=v[np.array(pick)]
            local.append((G[i,who,None].swapaxes(-1,-2)@(pts-J[i,who,None])[...,None])[...,0])
            tree=cKDTree(v[i_trunk]);_,near=tree.query(pts.reshape(-1,3),k=9)
            region=v[i_trunk[near]];cent=region.mean(1);r=region-cent[:,None]
            normal=np.linalg.eigh(r.transpose(0,2,1)@r)[1][:,:,0]
            center=J[i,labels[i_trunk[near[:,0]]]]
            normal*=np.sign(((cent-center)*normal).sum(1))[:,None]
            normals.append(normal.reshape(4,18,3));anchors.append(cent.reshape(4,18,3))
    local=T(np.stack(local));normals=T(np.stack(normals));anchors=T(np.stack(anchors))
    base=T(start[ids,14:28].reshape(n,2,7));B=T(bones[2:]);H=T(orig[:,15:17]);K=T(orig[:,17:19]);end=T(orig[:,19:21]);g=H@K
    unit=torch.nn.functional.normalize;axis=unit(rotate(H,B[:,0])+rotate(g,B[:,1]),dim=-1)
    P=T(J[:,[13,14]]);par=T(G[:,[13,14]])
    shoulder_rel=rotate(par.transpose(-1,-2),T(J[:,16:18])-P)
    core=T(start[ids,40:46].reshape(n,2,3));pre_collar=par@E(-core)
    chosen=[5,6,7,8,9,10];owners=[16,17,18,19,20,21]
    offsets=T((G[:,owners].swapaxes(-1,-2)@(CO[:,chosen]-J[:,owners])[...,None])[...,0])
    bias=T(UV[:,chosen])-proj.proj(T(CO[:,chosen])/proj.ratio,ids)
    src_xy=det[:,chosen,:2];conf=np.nan_to_num(np.clip((det[:,chosen,2]-.66)/1.6,0,1))
    eprev=np.linalg.norm(par_uv[:,chosen]-src_xy,axis=-1)
    conf*=np.isfinite(eprev)&(eprev<65)
    aim=T(np.nan_to_num(src_xy));w=T(conf);gate=T(feather)[:,None,None]
    depth=T(m.camera.midpoint['values'][ids,13:16]*m.camera.scale*m.ref.binding.ratio-J[:,0])
    depth=unit(depth,dim=-1)
    def forward(p):
        dc=.26*torch.tanh(p[:,:,:3])*gate
        u=.85*torch.tanh(p[:,:,3:])*gate
        C=pre_collar@E(core+dc)
        sh=P+rotate(C,shoulder_rel)
        S=E((base[:,:,:1]+u[:,:,:1])*axis+base[:,:,3:6]+u[:,:,1:4])
        R1=C@S@H@E(base[:,:,1:2]*unit(B[:,0],dim=-1))
        R2=C@S@g@E((base[:,:,6:7]+u[:,:,4:5])*B[:,2])@E(base[:,:,2:3]*unit(B[:,1],dim=-1))
        R3=C@g@end
        el=sh+rotate(R1,B[:,0]);wr=el+rotate(R2,B[:,1])
        rot=torch.cat([R1,R2,R3],1);pos=torch.cat([sh,el,wr],1)
        uv=proj.proj((pos+rotate(rot,offsets))/proj.ratio,ids)+bias
        samples=pos[:,2:,None]+rotate(rot[:,2:,None],local)
        clearance=((samples-anchors)*normals).sum(-1)
        return uv,clearance,wr,dc,u
    zero=torch.zeros((n,2,8),device='cuda');_,clear0,wr0,_,_=forward(zero)
    options=[start.copy()]
    for push,strength in ((.018,1.),(.07,1.),(-.035,1.),(.04,2.4)):
        v=torch.nn.Parameter(zero.clone());opt=torch.optim.Adam([v],lr=.027)
        for step in range(180):
            uv,c,wr,dc,u=forward(v)
            err=(uv-aim).norm(dim=-1)
            optical=(torch.sqrt(.65+err**2)*w).mean()+.85*(torch.relu(err-10)*w).mean()
            harm=torch.relu(torch.minimum(clear0+.0015,torch.full_like(clear0,.003))-c)
            collision=harm.square().max(dim=-1).values.mean()*17500+harm.square().mean()*9000
            shift=((wr-wr0)*depth[:,None]).sum(-1)
            cost=optical+strength*collision+130*(shift-push*gate[:,:,0]).square().mean()
            cost+=10*u.square().mean()+24*dc.square().mean()+70*u.diff(dim=0).square().mean()+85*dc.diff(dim=0).square().mean()
            cost+=140*u.diff(n=2,dim=0).square().mean()
            opt.zero_grad();cost.backward();opt.step()
            if step in (90,145):opt.param_groups[0]['lr']*=.42
        x=start.copy();x[ids,40:46]+=dc.detach().cpu().numpy().reshape(n,6)
        inc=u.detach().cpu().numpy()
        for side in (0,1):
            j=14+7*side;x[ids,j]+=inc[:,side,0];x[ids,j+3:j+7]+=inc[:,side,1:]
        options.extend([start+.55*(x-start),x])
    cache=Path(read_json(BASE/'player_mesh_check.json')['cache'])
    with np.load(cache/'state.npz') as z:
        surface=SurfaceAudit(m,{k:z[k][:1] if k in ('skate_lower','skate_upper') else z[k]
                            for k in ('skate_lower','skate_upper','skate_lower_faces','skate_upper_faces')})
    video.start_worker(src);ref=packet['counts'][ids];base_pixels=observed[ids]
    def assess(x):
        m.ref.continuous_skate_mount.set_anatomy(x,bones)
        video.motion.ref.continuous_skate_mount.set_anatomy(x,bones)
        pix=[];cc=[];uv=[]
        for block in np.array_split(np.arange(n),18):
            ii=ids[block];q=m(t[ii],surface=True)
            cc.extend(surface.scan(np.concatenate([q['body_vertices_m'],q['shoe_lower_m'][:,0],q['shoe_upper_m'][:,0],q['shoe_lower_m'][:,1],q['shoe_upper_m'][:,1]],1))[0])
            times=(m.ref.times[ii,None]+np.linspace(-.5,.5,5)*m.camera.readout_times(ii)[:,None]).ravel()
            xyz=m.ref.world(m.ref.at(times))['coco'].reshape(len(ii),5,17,3)
            uv.extend(moving_projection(m.camera,xyz,ii)['uv'])
            for j,mask in zip(ii,video.renderer.masks(ii)):
                ob,ms,fg=video.source_residual(j,mask);pix.append([*ob.ravel(),*ms.ravel(),fg])
        a=np.asarray(pix);c=np.asarray(cc);err=np.linalg.norm(np.asarray(uv)-det[:,:,:2],axis=-1)
        gear=((np.nan_to_num(a[:,:4]-base_pixels[:,:4])>1e-7)|(a[:,4:8]>base_pixels[:,4:8])|(np.isfinite(base_pixels[:,:4])&~np.isfinite(a[:,:4]))).any(1)
        collisions=(~ref.any(1)&c.any(1))|((c>ref+45)&(c>1.4*ref)).any(1)
        fg=np.nan_to_num(a[:,-1]-base_pixels[:,-1])
        bad=gear|collisions|(fg<-.017)
        score=np.where(det[:,:,2]>.9,np.clip(err-10,-3,25),0).sum(1)+.035*np.clip(c.sum(1)-ref.sum(1),-180,180)-140*fg
        return bad,score,c,err,fg
    allcost=[]
    for j,x in enumerate(options):
        bad,score,_,er,fg=assess(x)
        if j:score[bad]=1.e6
        allcost.append(score);log('Lutz visible arm search',choice=j,invalid=int(bad.sum()),
                body_p90=float(np.percentile(er[det[:,:,2]>.9],90)),iou_delta=float(fg.mean()))
    v=np.stack(allcost,1);cum=v[0].copy();hist=np.zeros_like(v,dtype=int)
    xr=np.stack([x[ids] for x in options],1)
    for i in range(1,n):
        change=xr[i,:,None]-xr[i,None]
        cost=cum[:,None]+9*np.sum(change**2,-1)+2*np.amax(abs(change),axis=-1)
        hist[i]=cost.argmin(0);cum=v[i]+cost.min(0)
    lookup=np.zeros(n,int);lookup[-1]=cum.argmin()
    for i in range(n-1,0,-1):lookup[i-1]=hist[i,lookup[i]]
    from scipy.ndimage import gaussian_filter1d
    weights=gaussian_filter1d(np.eye(len(options))[lookup],.7,axis=0,truncate=3)
    x=start.copy();x[ids]+=np.sum((xr-start[ids,None])*weights[:,:,None],1)
    while True:
        bad,score,c,er,fg=assess(x)
        usable=(tz>=116.74)&(tz<=118.98)
        log('Lutz visible arm path',invalid=int(bad.sum()),iou_delta=float(fg[usable].mean()),
                body_p90=float(np.percentile(er[(det[:,:,2]>.9)&usable[:,None]],90)))
        if not bad.any():break
        w0=taper(bad,1.4)
        new=start.copy();new[ids]+=w0[:,None]*(x[ids]-start[ids])
        if np.array_equal(new,x):raise RuntimeError('Unmodified pose rejected')
        x=new
    save(x,bones,dest,pelvis);packet['counts'][ids]=c;packet['model']=digest(dest/'candidate.npz')
    np.savez_compressed(OUT/'reviewed_scan.npz',**packet)


if __name__=='__main__':run()
