"""Native source factors. Single anatomical association per track, no source pixels from reservations."""
import itertools
import json
from pathlib import Path
import numpy as np


def edge_map(shell, material):
    pairs=np.array(list(itertools.combinations(range(14),2)));a=shell[pairs[:,0]];d=shell[pairs[:,1]]-a
    u,inv=np.unique(material.round(6),axis=0,return_inverse=True);v=u[:,None]-a
    f=np.clip((v*d).sum(2)/(d*d).sum(1),0,1);e=np.linalg.norm(v-f[...,None]*d,axis=-1);k=e.argmin(1)
    if e.min(1).max(initial=0)>3e-6: raise ValueError('Unbound leather edge')
    f=f[np.arange(len(k)),k][inv];return pairs[k[inv]],np.stack((1-f,f),1)


def equipment_local(packet, leather_packet):
    from .programme_world_player import equipment
    m=packet['mount_local_m'];shift=m-leather_packet['mount_local_m'];np.testing.assert_allclose(shift,np.broadcast_to(shift[:,:1],shift.shape),atol=1e-8)
    cut=np.einsum('sij,i->sj',m[:,:3],[.15,.4,.45]);return np.concatenate([m,m[:,:3].mean(1)[:,None],cut[:,None],equipment(packet)[:,:14],equipment(leather_packet)[:,:14]+shift[:,:1]],1)


def projection(model,cam,cloud):
    from .programme_motion_overlay import optical,camera_nodes
    poses=camera_nodes(cam);n=len(model.times);scale=cam.info['metres_per_scene_unit'];blocks=[]
    for first in range(0,n,192):
        ids=np.arange(first,min(first+192,n));t=model.times[ids];tau=cam.readout_times(ids);abc=[]
        for f,c in zip((-.5,0,.5),poses):
            y=model(np.clip(t+f*tau,model.times[0],model.times[-1]));foot=y['joints'][:,[7,8]];p=foot[:,:,None]+np.einsum('nfij,fkj->nfki',y['rotations'][:,[7,8]],cloud)
            xyz=np.concatenate([y['joints'][:,[4,5],None],foot[:,:,None],p],2).reshape(len(ids),-1,3);uv=optical(xyz,c,ids,scale);depth=np.einsum('ni,nki->nk',c['rotation'][ids,2],xyz-scale*c['centre'][ids,None]);abc.append(np.dstack((uv,depth)))
        a,m,b=abc;pix=m
        for _ in range(3):
            row=(2*pix[:,:,1:2]/1079-1).clip(-1,1);pix=m+.5*row*(b-a)+.5*row**2*(b+a-2*m)
        blocks.append(pix.reshape(len(ids),2,-1,3))
    return np.concatenate(blocks)


def prepare(a,w,model,cam,log):
    from .quality_leg import reserved_mask,track_allowed
    from .action_clip_input import _sha256
    from .programme_world_player import equipment
    pts=model.packet['pts'];t=model.times;n=len(pts);F=w/'full_world';Q=w/'quality_1128';files={}
    def register(path):
        path=Path(path);files[str(path)]=_sha256(path);return path
    def doc(path):
        r=json.loads(register(path).read_text(encoding='utf8'));src=r.get('source_sha256');
        if src and src!=str(model.packet['source_sha256']):raise ValueError('Foreign source '+str(path))
        if r.get('camera_sha256',str(model.packet['camera_sha256']))!=str(model.packet['camera_sha256']):raise ValueError('Foreign camera')
        if 'time_base' in r:np.testing.assert_array_equal(r['time_base'],model.packet['time_base'])
        return r
    sd=cam.shot_ids;reservation=doc(Q/'reserved_pts.json');blocked=reserved_mask(pts,sd,reservation);events=doc(a/'body_events_1123.json');assert events['footwear_appearance']['coverage']=='tights_over_cuff'
    visible=np.broadcast_to((~blocked)[:,None],(n,2)).copy();protected=np.zeros(n,bool);plant=np.zeros((n,2));spin=np.zeros(n,bool)
    for e in events['lower_body_crop']:
        lo,hi=e['range'];visible[(t>=lo)&(t<=hi)]=False;protected|=(t>=lo)&(t<=hi+.08)
    for e in events['footwear_appearance']['near_board']:
        lo,hi=e['anchors'][0][0],e['anchors'][-1][0];visible[(sd==e['shot'])&(t>=lo)&(t<=hi)]=False
    for e in events['hidden_free_skate']:
        lo,hi=e['range'];visible[(t>=lo)&(t<=hi),int(e['side']=='right')]=False
    for e in events['flights']:protected|=(t>=e['takeoff'][0]-.32)&(t<=e['landing'][1]+.32)
    for e in events['spin_holds']+events['landing_support']+doc(a/'body_glides_transfer_1124.json')['glides']:
        lo,hi=e['range'];foot=e.get('support',e.get('side',e.get('foot')));mask=(t>=lo)&(t<=hi)
        if foot not in ('left','right'):continue
        plant[mask,int(foot=='right')]=1
        if 'form' in e:spin|=mask
    # Strong photographed 463 spin dynamics; conservative margin around the previously failed one-sided acceleration.
    protected|=(t>=177.30)&(t<=177.80)
    with np.load(register(F/'world_jin393.npz')) as z: cloud=equipment_local(model.packet,z)
    log('project_parent',device='CPU',exposures=n,reserved=int(blocked.sum()),reserved_sha256=files[str(Q/'reserved_pts.json')]);proj=projection(model,cam,cloud);uv=proj[...,:2];dd=proj[...,2]
    # Point/normal factors reference stable material barycentrics in this foot. All include original UV (or displacement).
    point=[];flow=[];frag=[];skipped={};families=[]
    def family(name):
        if name not in families:families.append(name)
        return families.index(name)
    def deny(name,k):skipped[name]=skipped.get(name,0)+int(k)
    def ix(stamp):
        k=np.searchsorted(pts,stamp)
        if k>=n or pts[k]!=stamp:raise ValueError('Missing native PTS '+str(stamp))
        return k
    def pt(i,s,slot,tar,name,sigma,wt=1):
        if not visible[i,s]:deny(name,1);return
        point.append((i,s,[slot]*3,[1.,0.,0.],tar,[0.,0.],sigma,wt,family(name)))
    def rail(i,s,points,name,sigma,wt=1):
        if not visible[i,s]:deny(name,len(points));return
        for target in points:frag.append((i,s,target,sigma,wt/max(1,len(points)),family(name)))
    # Keep point confidence and anatomical side from the registered shot-local source machine. Do not switch sides to improve error.
    machine=[]
    for shot in dict.fromkeys(sd):
        ids=np.flatnonzero(sd==shot)
        with np.load(register(w/'subject_review'/(shot+'_limbs.npz'))) as z:
            np.testing.assert_array_equal(z['pts'],pts[ids]);assert str(z['source_sha256'])==str(model.packet['source_sha256']);raw=z['whole']
        for s in range(2):
            for name,slot,points in [('machine_knee',0,raw[:,13+s]),('machine_ankle',1,raw[:,15+s]),('machine_toe',3,np.stack((raw[:,17+3*s],raw[:,18+3*s])).mean(0)),('machine_heel',4,raw[:,19+3*s])]:
                poss=points[:,:2];err=np.linalg.norm(uv[ids,s,slot]-poss,axis=1);distance=np.linalg.norm(poss-uv[ids,1-s,slot],axis=1)
                good=(points[:,2]>2.1)&np.isfinite(points).all(1)&(poss[:,0]>3)&(poss[:,0]<1917)&(poss[:,1]>3)&(poss[:,1]<1077)
                # Uncertain association downweights/excludes machine points. Do not use this censor for manual evidence, or claim machine tails as truth.
                for k in np.flatnonzero(good & visible[ids,s]):machine.append((ids[k],s,slot,poss[k]))
                good&=(err<60)&(err<distance+4);deny(name,int((good&blocked[ids]).sum()))
                for k in np.flatnonzero(good&visible[ids,s]):pt(ids[k],s,slot,poss[k],name,8 if slot==0 else 9,1)
    pair=doc(w/'floor_transfer_1127/source_only_pairs.json');pair_info=[]
    for row in pair['pairs']:
        ids=np.array([ix(v) for v in row['ticks']]);marks=row['marks'];sel=[]
        if len(marks) and visible[ids].all():
            obs=np.array([m['uv'] for m in marks]);choices=itertools.permutations(range(2),len(marks));sel=list(min(choices,key=lambda opt:np.linalg.norm(uv[ids,:,8].transpose(1,0,2)[list(opt)]-obs,axis=-1).sum()))
            for s,m in zip(sel,marks):
                for i,y in zip(ids,m['uv']):pt(i,s,8,y,'dev_pair',max(3,m['approx_source_read_radius_px']*.45),1)
        pair_info.append(dict(shot=row['shot'],ticks=row['ticks'],matched_sides=sel,marks=marks if sel else [],unscored=row['unscored']))
    # Historical unordered centres use a fixed parent-side assignment. S18 is an explicitly requested development example; keep other historical checks out of fitting.
    for r in doc(F/'world_jin463/whole_source_checks.json')['samples']:
        if r['role']=='boot_centres' and r['shot']=='s18' and r['pts']==round(139.92*12800):pt(ix(r['pts']),r['model_index'],8,r['source_xy'],'dev_s18',5)
    cut=doc(a/'body_spin_cut_1125.json');detail=doc(a/'body_spin_cut_detail_1125.json')
    for r in cut['steel']:
        if r['role']=='fit':pt(ix(r['pts']),r['side'],6,r['uv'],'cut_steel',4)
    for r in cut['body']+detail['rows']:
        if r['role']!='fit':continue
        for key,s,slot in [('left_knee',0,0),('right_boot',1,9)]:
            if key in r:pt(ix(r['pts']),s,slot,r[key],'cut_'+key,5)
    for e in doc(a/'body_sit_dense_1124.json')['actions']:
        for r in e['rows']:
            for s,side in enumerate(('left','right')):
                if side+'_boot' in r['uv']:pt(ix(r['pts']),s,8,r['uv'][side+'_boot'],'sit_boot',8)
    for e in doc(a/'body_sit_knee_boot_1124.json')['holds']:
        s=int(e['side']=='right')
        for r in e['rows']:
            if r.get('role')!='fit':continue
            for k,slot in [('free_knee',0),('free_boot',8)]:
                if k in r:pt(ix(r['pts']),1-s,slot,r[k],k,7)
    for r in doc(a/'body_camel_sweep_1125.json')['rows']:
        if r['role']=='fit' and 'free_knee' in r:pt(ix(r['pts']),0,0,r['free_knee'],'free_knee',6)
    for r in doc(a/'body_skate_samples_1123.json')['full_fit']:
        if r['role']=='fit':rail(ix(r['pts']),int(r['foot']=='right'),r['segment'],'named_visible_rail',5)
    for r in doc(a/'body_twizzle_rails_1125.json')['rows']:
        if r['role']=='fit':rail(ix(r['pts']),int(r['side']=='right'),r['source_uv'],'twizzle_rail',6)
    # This file is the current compiled numerical readings used by 463 (flattened, preserving role and side). Use only rows with original UV, never residuals.
    for name in ['body_runner_cross_1124.json','body_runner_glide_1124.json','body_runner_grip_steel_1124.json','body_runner_spin_exit_1124.json','body_runner_swing_1124.json','body_turning_toe_1125.json']:
        for win in doc(a/name)['windows']:
            s=int(win['side']=='right')
            for r in win.get('reads',[]):
                if r['role']!='fit':continue
                i=ix(r['pts'] if 'pts' in r else round(r['t']*12800));sigma=r.get('sigma_px',5)
                if 'curve' in r:rail(i,s,r['curve'],'named_visible_rail',sigma)
                if 'ends_uv' in r:
                    v=np.array(r['ends_uv']);old=uv[i,s,[5,7]]
                    if not r.get('heel_first',False) and np.linalg.norm(old-v[::-1],axis=1).sum()<np.linalg.norm(old-v,axis=1).sum():v=v[::-1]
                    for slot,y in zip((5,7),v):pt(i,s,slot,y,'named_ends',sigma)
                if 'toe_uv' in r:pt(i,s,3,r['toe_uv'],'named_toe',sigma)
    # Normal matches in a half sock do not constrain the hidden collar. Bind each original edge to the same current shell stations.
    manifest=doc(F/'world_jin463/exposed_boot_review.json');ep=register(manifest['evidence']);assert files[str(ep)]==manifest['evidence_sha256'];oldpath=register(ep.parent.with_suffix('.npz'))
    with np.load(oldpath) as zp:orig_shell=equipment(zp)[:,:14]
    with np.load(ep) as z:
        np.testing.assert_array_equal(z['pts'],pts);assert str(z['source_sha256'])==str(model.packet['source_sha256']) and str(z['parameter_sha256'])==files[str(oldpath)]
        weight=z['weight'];hold=z['hold'];manual=z['manual'];material=z['material'];normal=z['normal'];offset=z['offset'];pos=z['uv'];rw=z['rail_weight'];rn=z['rail_norm'];ro=z['rail_offset']
    prior=[]
    for shot in dict.fromkeys(sd):
        with np.load(register(ep.parent/(shot+'.npz'))) as z:
            np.testing.assert_array_equal(z['pts'],pts[sd==shot]);assert all(str(z[k])==str(model.packet[k]) for k in ('source_sha256','camera_sha256'));prior.append(z['skate6_uv'])
    railref=np.concatenate(prior)[:,:,3:]
    for s in range(2):
        good=(weight[:,s]>.31)&~hold[:,s];deny('lower_outline',np.count_nonzero(good&blocked[:,None]));f,k=np.where(good&visible[:,s,None]);ids,coef=edge_map(orig_shell[s],material[f,s,k]);norm=normal[f,s,k];target=pos[f,s,k]+offset[f,s,k,None]*norm
        idx=np.column_stack((ids+10,ids[:,1]+10));co=np.column_stack((coef,np.zeros(len(coef))));fam=family('lower_outline');point.extend(zip(f,np.full(len(f),s),idx,co,target,norm,np.full(len(f),4),weight[f,s,k],np.full(len(f),fam)))
        good=rw[:,s]>.32;deny('steel_ridge',np.count_nonzero(good&blocked[:,None]));f,k=np.where(good&visible[:,s,None]);side=k//5;alpha=np.linspace(.14,.86,5)[k%5];co=np.column_stack((1-alpha,alpha,np.zeros(len(f))));idx=np.column_stack((5+side,6+side,6+side));norm=rn[f,s,k];orig=(1-alpha[:,None])*railref[f,s,side]+alpha[:,None]*railref[f,s,side+1];target=orig+norm*ro[f,s,k,None];fam=family('steel_ridge');point.extend(zip(f,np.full(len(f),s),idx,co,target,norm,np.full(len(f),4),rw[f,s,k],np.full(len(f),fam)))
    # Use first-lag measured photo flow on the original visible leather material; second lag is deliberately not fitted.
    path=register(F/'world_jin393/leather_material_tracks.npz')
    with np.load(path) as z:
        assert str(z['source_sha256'])==str(model.packet['source_sha256']) and str(z['camera_sha256'])==str(model.packet['camera_sha256']) and str(z['parameter_sha256'])==files[str(F/'world_jin393.npz')];np.testing.assert_array_equal(pts,z['pts']);end,step,side,tri,bary,x,y=[z[k] for k in ('end','step','side','tri','bary','x','y')]
    keep=(sd[end]==sd[end-step])&track_allowed(~blocked,end,step)&np.choose(side,[track_allowed(visible[:,s],end,step) for s in range(2)]);deny('leather_flow_all_lags',int((~track_allowed(~blocked,end,step)).sum()));e=end[keep];b=e-step[keep];ss=side[keep];tr=tri[keep]+24;bw=bary[keep];obs=y[keep]-x[keep];ww=[]
    for i in [b,e]:
        depth=dd[i[:,None],ss[:,None],tr];v=bw*depth;ww.append(v/v.sum(1,keepdims=True))
    arr={}
    for tag,seq,keys in [('p',point,'i s ids bary target normal sigma wt family'),('r',frag,'i s target sigma wt family'),('m',machine,'i s slot target')]:
        for k,values in zip(keys.split(),zip(*seq)):arr[tag+'_'+k]=np.asarray(values)
    arr.update(f_i=e,f_b=b,f_s=ss,f_ids=tr,f_bary0=ww[0],f_bary1=ww[1],f_target=obs,f_step=step[keep],cloud=cloud,proj=proj,blocked=blocked,visible=visible,protected=protected,plant=plant,spin=spin,families=np.array(families));
    counts={s:int(np.sum(blocked[sd==s])) for s in dict.fromkeys(sd)}
    meta=dict(files=files,pairs=pair_info,excluded_reserved_rows=skipped,reserved_exposures_by_shot=counts,geometry='Original rigid shell/finite-width strip + separate dimension-bound engineering template for pick, posts, plates, heel; not a new shoe calibration.',source_method='Historical/manual development landmarks and frozen-side machine proxies; mixed-frame tracks removed if any constituent PTS is guarded. No frozen reads or image selection in guarded windows.')
    return arr,meta
