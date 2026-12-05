"""Re-open the full proposal and compare same-clock, same-side evidence and physical proxies."""
import json
from pathlib import Path
import numpy as np


def union_counts(a,b,band):
    x=(a < -band).any(1);y=(b < -band).any(1)
    return dict(before=int(x.sum()),after=int(y.sum()),new=int((~x&y).sum()),resolved=int((x&~y).sum()),n=len(x))


def stats(v):
    v=np.asarray(v).ravel();return None if not len(v) else {k:round(float(x),6) for k,x in zip(('p50','p90','p99','max'),np.percentile(v,[50,90,99,100]))}


def pair(a,b):
    return dict(n=int(len(a)),parent=stats(a),proposal=stats(b),grow5=int(np.count_nonzero(b>a+5)),improve5=int(np.count_nonzero(b<a-5)))


def errors(d,proj):
    uv=proj[...,:2];dep=proj[...,2];r={};fam=d['families']
    def interp(i,s,idx,w):return (uv[i[:,None],s[:,None],idx]*w[...,None]).sum(1)
    i,s,idx,w=[d['p_'+f] for f in ('i','s','ids','bary')];delta=interp(i,s,idx,w)-d['p_target'];en=np.linalg.norm(delta,axis=-1);norm=np.linalg.norm(d['p_normal'],axis=-1)>0;en[norm]=abs((delta[norm]*d['p_normal'][norm]).sum(1))
    for j in np.unique(d['p_family']):
        mask=d['p_family']==j;r[fam[j]]=(i[mask],s[mask],en[mask])
    i,s=d['r_i'],d['r_s'];ends=uv[i,s,5:8];v=d['r_target'][:,None]-ends[:,:-1];b=ends[:,1:]-ends[:,:-1];f=np.clip((v*b).sum(-1)/np.maximum(.01,(b*b).sum(-1)),0,1);en=np.linalg.norm(v-f[...,None]*b,axis=-1).min(1)
    for j in np.unique(d['r_family']):
        mask=d['r_family']==j;r[fam[j]]=(i[mask],s[mask],en[mask])
    end,b,s,ids=d['f_i'],d['f_b'],d['f_s'],d['f_ids'];xy=[]
    # Undo the parent's perspective multiplication before applying the candidate's depth to the same barycentric material.
    for k,i in enumerate((b,end)):
        dep0=d['proj'][i[:,None],s[:,None],ids,2];wt=d['f_bary'+str(k)]/dep0*dep[i[:,None],s[:,None],ids];wt/=wt.sum(-1,keepdims=True);xy.append(interp(i,s,ids,wt))
    en=np.linalg.norm(xy[1]-xy[0]-d['f_target'],axis=-1)
    for lag in (1,2):
        m=d['f_step']==lag;r['leather_'+str(lag)]=(end[m],s[m],en[m]);m&=np.linalg.norm(d['f_target'],axis=1)<3;r['stationary_leather_'+str(lag)]=(end[m],s[m],en[m])
    i,s,k=d['m_i'],d['m_s'],d['m_slot'];en=np.linalg.norm(uv[i,s,k]-d['m_target'],axis=-1)
    for j,name in ((0,'knee'),(1,'ankle'),(3,'toe'),(4,'heel')):
        m=k==j;r['all_eligible_machine_'+name]=(i[m],s[m],en[m])
    return r


def kinematics(model,t,groups):
    from .programme_world_motion import quat_matrices
    v=np.concatenate(list(groups.values()),1);slices={};at=0
    for key,cloud in groups.items():slices[key]=slice(at,at+cloud.shape[1]);at+=cloud.shape[1]
    levels=[];mid=[];speed=[];joints=[];com=[];knee=[];boots=[]
    for start in range(0,len(t),160):
        tt=t[start:start+160];st,_,_,vg=model.velocities(tt);R=st['rotations'][:,[7,8]];J=st['joints'];low=J[:,[7,8],2,None]+np.einsum('nsj,svj->nsv',R[:,:,2],v);levels.append(np.stack([low[:,:,sl].min(2) for sl in slices.values()],-1));mid.append(st['skates'][:,:,4]);speed.append(np.linalg.norm(vg[:,:,3:],axis=-1));joints.append(J[:,[4,5,7,8]]);com.append(st['com']);q=model.rot(tt)[:,[4,5]];k=quat_matrices(q);knee.append(np.arctan2(k[...,2,1],k[...,1,1]));boots.append(st['skates'])
    return dict(z=np.concatenate(levels),mid=np.concatenate(mid),speed=np.concatenate(speed),joints=np.concatenate(joints),com=np.concatenate(com),knee=np.concatenate(knee),boots=np.concatenate(boots))


def focus_sheet(reg,model,candidate,cam,d,out):
    """Return source-only and same-crop projections; no held-out photo can enter the selection."""
    import av, cv2
    from fractions import Fraction
    from .programme_motion_overlay import project_material
    from PIL import Image,ImageDraw
    rec=json.loads(Path(reg).read_text(encoding='utf8'));fpsbase=Fraction(*[int(x) for x in model.packet['time_base']]);times=[107.90,107.94,135.42,135.46,139.92,171.06,171.08,171.22,177.56];ticks=np.rint(np.asarray(times)/float(fpsbase)).astype(int);ix=np.searchsorted(model.packet['pts'],ticks);np.testing.assert_array_equal(model.packet['pts'][ix],ticks);assert not d['blocked'][ix].any()
    nodes=lambda st:np.concatenate([st['joints'][:,[4,5]],st['skates'].reshape(len(st['skates']),12,3)],1);uv=[project_material(cam,fn,ix,nodes)[...,:2] for fn in [model,candidate]];sheet=Image.new('RGB',(960,len(ix)*158),(24,24,24));draw=ImageDraw.Draw(sheet)
    with av.open(rec['source']['path']) as movie:
        stream=movie.streams.video[0];assert stream.time_base==fpsbase
        for r,(tick,i) in enumerate(zip(ticks,ix)):
            movie.seek(int(tick),stream=stream,backward=True);frame=next(pic for pic in movie.decode(stream) if pic.pts>=tick);assert frame.pts==tick;rgb=frame.to_ndarray(format='rgb24');ref=uv[0][r].reshape(-1,2);regs=ref[2:].reshape(2,6,2);mid=(regs.max((0,1))+regs.min((0,1)))/2;span=np.ptp(regs.reshape(-1,2),axis=0);width=max(240,span[0]+100,(span[1]+80)*2.2);height=width/2.2;lo=np.maximum(0,np.minimum([1920-width,1080-height],mid-[width/2,height/2])).astype(int);hi=(lo+[width,height]).astype(int);draw.text((2,r*158+1),f'{times[r]:.2f} s   PTS {tick}  {cam.shot_ids[i]}       source                        463  L cyan / R orange                    proposal  L cyan / R orange',fill='white')
            for col in range(3):
                im=rgb.copy()
                if col:
                    for s,v in enumerate(uv[col-1][r][2:].reshape(2,6,2)):
                        g=np.rint(v).astype(int);color=[(0,207,255),(255,138,49)][s];cv2.polylines(im,[g[[3,4,5]]],False,color,2,cv2.LINE_AA);cv2.line(im,tuple(g[1]),tuple(g[2]),color,1,cv2.LINE_AA);cv2.circle(im,tuple(np.rint(v[:3].mean(0)).astype(int)),4,color,1,cv2.LINE_AA)
                sheet.paste(Image.fromarray(im[lo[1]:hi[1],lo[0]:hi[0]]).resize((320,140)),(col*320,r*158+17))
    sheet.save(out,quality=93)


def review(model,cam,d,meta,dest,q,log):
    from .action_clip_input import _sha256
    from .quality_leg import hardware
    from .quality_leg_evidence import projection
    from .programme_world_motion import ProgrammeMotion
    p=model.packet;new=ProgrammeMotion(dest);arms=np.setdiff1d(np.arange(55),[1,2,4,5,7,8]);assert set(p)==set(new.packet)
    for name,old in p.items():
        a,b=(old[:,arms],new.packet[name][:,arms]) if name=='local_quaternion' else (old,new.packet[name]);np.testing.assert_array_equal(a,b)
    pts=p['pts'];t=model.times;n=len(t);sd=cam.shot_ids;F=dest.parent;w=q.parent;sha=_sha256(dest);eta=np.linalg.norm(new.packet['local_quaternion']-p['local_quaternion'],axis=-1).max(1);changed=eta>1e-8;protected=d['protected'];assert not changed[protected].any();quarter=np.r_[np.stack([t[:-1]+v*np.diff(t) for v in [0,.25,.5,.75]],1).ravel(),t[-1]];nguard=int(d['blocked'].sum());log('review_exact',device='CPU',sha256=sha,native=n,quarter=len(quarter),reserved=nguard)
    px=projection(new,cam,d['cloud']);old_px=d['proj'];e0,e1=errors(d,old_px),errors(d,px);assert set(e0)==set(e1);assert not any(np.any(d['blocked'][v[0]]) for v in e0.values())
    gr,dims=hardware(p);keys=list(gr);gold,gn=[kinematics(fn,quarter,gr) for fn in (model,new)];gk=keys.index('registered_rail');gs=keys.index('registered_shell');legs_delta=np.linalg.norm(gn['joints']-gold['joints'],axis=-1);shots=np.array(sd);native=np.arange(n);leg_angle=np.rad2deg(4*np.arcsin(np.clip(eta/2,0,1)))
    def source(mask,names=None):
        ret={}
        for k,(idx,side,err) in e0.items():
            if names and k not in names:continue
            m=mask[idx];ret[k]=pair(err[m],e1[k][2][m]);ret[k]['source_pts_count']=int(np.unique(pts[idx[m]]).size)
        return ret
    def hardware_report(mask):
        a,b=gold['z'][mask],gn['z'][mask];tm=quarter[mask];out={}
        for j,key in enumerate(keys):
            low=a[:,:,j];post=b[:,:,j];out[key]=dict(mm20=union_counts(low,post,.020),mm5=union_counts(low,post,.005),min_m=[float(low.min()),float(post.min())],worst_new_s=float(tm[post.min(1).argmin()]))
        return out
    mask_all=np.ones(n,bool);tmask_all=np.ones(len(quarter),bool);nativemask=np.arange(len(quarter))%4==0;prog_src=source(mask_all);metrics={}
    for nm,idx,slot in [('knee',0,0),('ankle',2,1)]:
        i,s,value=e0['all_eligible_machine_'+nm];m=legs_delta[4*i,idx+s]>.001;metrics[nm]=pair(value[m],e1['all_eligible_machine_'+nm][2][m])
    spans=json.loads((w/'floor_transfer_1127/block_routes.json').read_text(encoding='utf8'))['blocks'];blocks=[];in_blocks=np.zeros(n,bool)
    def region(mask):
        ii=np.flatnonzero(mask);sl=slice(4*ii[0],4*ii[-1]+1);m=slice(ii[0],ii[-1]+1);src=source(mask,{'all_eligible_machine_knee','all_eligible_machine_ankle','lower_outline','steel_ridge','leather_1','leather_2','stationary_leather_2','named_visible_rail','dev_pair','cut_steel','free_knee','sit_boot','twizzle_rail'});z0,z1=gold['z'][sl,:,gk],gn['z'][sl,:,gk];return dict(first_pts=int(pts[ii[0]]),last_pts=int(pts[ii[-1]]),seconds=t[ii[[0,-1]]].tolist(),shots=list(dict.fromkeys(sd[ii])),n=len(ii),changed=int(changed[m].sum()),reserved=int(d['blocked'][m].sum()),max_joint_change_mm=round(float(1000*legs_delta[sl].max()),4),max_local_change_deg=round(float(leg_angle[m].max()),3),rail_mm20_native=union_counts(z0[::4],z1[::4],.020),rail_mm20_quarter=union_counts(z0,z1,.020),min_rail_m=[float(z0.min()),float(z1.min())],max_blade_speed_m_s=[float(x['speed'][sl].max()) for x in (gold,gn)],source=src)
    for idx,sp in enumerate(spans):
        mask=(pts>=sp['first_pts'])&(pts<=sp['last_pts']);in_blocks|=mask;blocks.append(dict(block=idx+1,**region(mask)))
    sdrows={str(s):region(sd==s) for s in dict.fromkeys(sd)};ages=meta['files'];evpath=next(Path(x) for x in ages if x.endswith('body_events_1123.json'));ev=json.loads(evpath.read_text(encoding='utf8'));glides=json.loads(evpath.with_name('body_glides_transfer_1124.json').read_text(encoding='utf8'))['glides'];actions={};spin=[]
    for k,e in enumerate(ev['spin_holds']+glides+ev['landing_support']):
        form=e.get('form',e.get('name','glide'));name=f'{k+1}_{form}';lo,hi=e['range'];mask=(t>=lo)&(t<=hi);m=(quarter>=lo)&(quarter<=hi);s=e.get('support',e.get('foot',e.get('side')));res=region(mask);res.update(form=form,support=s)
        if s in ('left','right'):
            side=int(s=='right');res['support_rail_height_m']=[stats(v['z'][m,side,gk]) for v in (gold,gn)];res['free_rail_speed_m_s']=[stats(v['speed'][m,1-side]) for v in (gold,gn)]
        if 'form' in e:
            tt=np.unique(np.r_[quarter[m],np.nextafter(t[mask],-np.inf)]);values=[np.concatenate([fn.com_acceleration(zz)[:,2] for zz in np.array_split(tt,max(1,len(tt)//170))]) for fn in (model,new)];res['continuous_COM_az']=dict(n=len(tt),minimum=[float(z.min()) for z in values],min_at_s=[float(tt[z.argmin()]) for z in values],below_minus11=[int(np.sum(z<-11)) for z in values]);spin.append(res['continuous_COM_az'])
        actions[name]=res
    flights=[]
    for e in ev['flights']:
        a,b=e['takeoff'][0]-.26,e['landing'][1]+.26;m=(quarter>=a)&(quarter<=b);flights.append(dict(name=e['name'],seconds=[a,b],steps=int(m.sum()),max_joint_change_m=float(legs_delta[m].max()),max_com_delta_m=float(abs(gn['com'][m]-gold['com'][m]).max()),max_steel_speed_delta_m_s=float(abs(gn['speed'][m]-gold['speed'][m]).max())))
    assert max(f['max_joint_change_m'] for f in flights)<1e-12
    cases=[]
    for row in meta['pairs']:
        ids=np.searchsorted(pts,row['ticks']);obs=[]
        for ss,mark in zip(row['matched_sides'],row['marks']):
            x=np.asarray(mark['uv']);o=old_px[ids,ss,8,:2]-x;y=px[ids,ss,8,:2]-x;obs.append(dict(parent_matched_side=ss,read_radius_px=mark['approx_source_read_radius_px'],position_px=[np.linalg.norm(v,axis=1).tolist() for v in [o,y]],displacement_error_px=[float(np.linalg.norm(v[1]-v[0])) for v in [o,y]]))
        cases.append(dict(shot=row['shot'],pts=row['ticks'],material=obs,unscored=row['unscored']))
    s18=[];id18=np.flatnonzero(d['p_family']==d['families'].tolist().index('dev_s18'))
    for k in id18:
        i=d['p_i'][k];s=d['p_s'][k];s18.append(dict(pts=int(pts[i]),side=int(s),src=d['p_target'][k].tolist(),position_error_px=[float(np.linalg.norm(v[i,s,8,:2]-d['p_target'][k])) for v in (old_px,px)]))
    cut=evpath.with_name('body_spin_cut_1125.json');cc=json.loads(cut.read_text(encoding='utf8'));ts=np.searchsorted(pts,cc['cut_pts']);i=4*np.arange(ts-2,ts+2);fmask=(t>=170.52)&(t<=171.72);flow=json.loads((w/'penultimate_entry_1125/same_camera_flow.json').read_text(encoding='utf8'));flow_rows=[]
    for r in flow['rows']:
        # Historical flow kinds 0 pelvis,1 left knee,2 head,3 right boot,4 left steel; only 4 used here.
        if r['kind']!=4:continue
        ii=np.searchsorted(pts,[r['pts'],r['end_pts']]);assert sd[ii[0]]==sd[ii[1]]
        if not fmask[ii].all() or d['blocked'][ii[0]:ii[1]+1].any():continue
        flow_rows.append(dict(role=r['role'],pts=pts[ii].tolist(),error_px=[float(np.linalg.norm(np.diff(v[ii,0,6,:2],axis=0)[0]-r['duv'])) for v in (old_px,px)]))
    cutout=dict(window=region(fmask),cut_pts=cc['cut_pts'],left_mid_horizontal_steps_m=[np.linalg.norm(np.diff(v['mid'][i,0,:2],axis=0),axis=1).tolist() for v in (gold,gn)],com_horizontal_steps_m=[np.linalg.norm(np.diff(v['com'][i,:2],axis=0),axis=1).tolist() for v in (gold,gn)],left_steel_flow=flow_rows,loaded_steel_development={})
    for role in ('fit','check'):
        entries=[r for r in cc['steel'] if r['side']==0 and r['role']==role and fmask[np.searchsorted(pts,r['pts'])] and not d['blocked'][np.searchsorted(pts,r['pts'])]];ii=np.searchsorted(pts,[r['pts'] for r in entries]);target=np.array([r['uv'] for r in entries]);cutout['loaded_steel_development'][role]=pair(*(np.linalg.norm(v[ii,0,6,:2]-target,axis=1) for v in (old_px,px)))
    accel=[float(fn.com_acceleration([177.56])[0,2]) for fn in (model,new)];focus=round(171.22*12800);fi=np.searchsorted(pts,focus)*4;cutout['171.22_left_low_and_middle_z_m']=[[float(v['z'][fi,0,gk]),float(v['mid'][fi,0,2])] for v in (gold,gn)]
    failure_path=F/'jin_floor_transfer_1127.npz';failure=ProgrammeMotion(failure_path);failure_az=float(failure.com_acceleration([177.56])[0,2]);sourcepath=next(x for x in meta['files'] if x.endswith('source_only_pairs.json'));failold=json.loads((w/'floor_transfer_1127/transfer.json').read_text(encoding='utf8'));assert failold['candidate_sha256']==_sha256(failure_path);assert failold['new_source_read_sha256']==meta['files'][sourcepath]
    report=dict(parent_sha256=meta['parent_sha256'],proposal_sha256=sha,failed_control_sha256=failold['candidate_sha256'],source_sha256=str(p['source_sha256']),camera_sha256=str(p['camera_sha256']),reserved_sha256=meta['reserved_sha256'],native=n,quarter_including_native=len(quarter),changed=int(changed.sum()),unchanged=int((~changed).sum()),changed_in_48=int((changed&in_blocks).sum()),changed_outside_48=int((changed&~in_blocks).sum()),native_in_48=int(in_blocks.sum()),n_blocks=len(blocks),shots=len(sdrows),protected_native=int(protected.sum()),changed_in_protected=int(changed[protected].sum()),guarded_native=nguard,changed_guarded_native=int(changed[d['blocked']].sum()),allowed_joints=[1,2,4,5,7,8],other_fields_bit_equal=len(p)-1,other_joints_bit_equal=len(arms),projection='Refit used rolling body parent image + fixed-camera local image Jacobian; review recomputes moving body in opening/mid/closing camera states and solves predicted row. Material streams are development/conditional proxies, not final blind validation.',fit_sources=prog_src,changed_joint_machine_over1mm=metrics,s13_s17_and_all_dev_pairs=cases,s18_dev=s18,cut=cutout,reserved_removed=meta['excluded_reserved_rows'],flights=flights,source_177_56_COM_az=dict(parent=accel[0],failed=failure_az,proposal=accel[1]),spin_min_COM_az=[min(z['minimum'][i] for z in spin) for i in range(2)],hardware_dimensions_m=dims,hardware_note=meta['geometry'],native_hardware=hardware_report(nativemask),quarter_hardware=hardware_report(tmask_all),n_native_union_changed_knee_or_ankle_over1mm=int((legs_delta[::4].max(1)>.001).sum()),per_shot=sdrows,action_windows=actions,limits=['Not a replacement equipment model. Photographed contacts and depths not measured independently.','Cut and old source-only S13/S17 pairs are development; fixed parent association is not a new anatomical annotation.','Machine eligibility excludes the known occluded ranges and photo guard; full eligible machine diagnostics do not use the fit-time agreement filter.','Rendered gear in 463 has no explicit pick/stanchion; these parts use a shared lower-skate engineering shape derived from the same ankle mount, not new athlete geometry.','No new whole-body surface collision or wearer fit test, no designation or player write.'])
    cut_seconds=quarter[(quarter>=170.52)&(quarter<=171.72)];cut_seconds=np.unique(np.r_[cut_seconds,np.nextafter(t[fmask],-np.inf)]);cutout['continuous_com_az_m_s2']=[]
    for fn in (model,new):
        aa=fn.com_acceleration(cut_seconds)[:,2];cutout['continuous_com_az_m_s2'].append(dict(min=float(aa.min()),min_source_s=float(cut_seconds[aa.argmin()]),max=float(aa.max())))
    def animation_screen(fn,v):
        k=fn.packet['local_quaternion'][:,[1,2,4,5,7,8]];dot=np.abs((k[1:]*k[:-1]).sum(-1));angs=np.rad2deg(2*np.arccos(np.clip(dot,-1,1)));return dict(max_local_step_deg=float(angs.max()),local_steps_over60deg=int((angs>60).sum()),global_rail_material_speed_m_s=stats(v['speed']),knee_native_min_deg=np.rad2deg(np.min(v['knee'][::4],axis=0)).tolist(),knee_native_below_minus5deg_counts=(v['knee'][::4]<np.deg2rad(-5)).sum(0).tolist())
    report['animation_proxy']=[animation_screen(fn,v) for fn,v in [(model,gold),(new,gn)]];cmp=q/'lower_cut_comparison.json'
    if cmp.exists():
        c=json.loads(cmp.read_text(encoding='utf8'))
        if c.get('trial_sha256')==sha:report['cut']['extra_source_and_criterion']=dict(path=str(cmp),sha256=_sha256(cmp),new_fit_exposures=len(c['rows']['rows']),direct_read_file=str(q/'lower_cut_underside.json'),direct_read_sha256=c['source_sha256'])
    report['source_focus_image']=str(q/'lower_focus.jpg')
    focus_sheet(evpath.with_name('s14_boards_1118.json'),model,new,cam,d,q/'lower_focus.jpg')
    (q/'lower_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8');(q/'lower_blocks.json').write_text(json.dumps(dict(parent=meta['parent_sha256'],candidate=sha,block_source=str(w/'floor_transfer_1127/block_routes.json'),blocks=blocks),ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8');log('review_complete',device='CPU',sha256=sha,changed=report['changed'],blocks=len(blocks),report=str(q/'lower_report.json'));return report
