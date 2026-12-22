"""Programme-wide native and inter-exposure motion screening, by physical landmark and shot."""
import numpy as np
from scipy.signal import savgol_filter


def coherent(values, shots, width=25):
    result=values.copy()
    for shot in np.unique(shots):
        use=shots==shot
        length=min(width,(int(use.sum())-1)//2*2+1)
        if length>=5:result[use]=savgol_filter(values[use],length,2,axis=0,mode='interp')
    return result


def acceleration(points,hz):
    return np.diff(points,n=2,axis=0)*hz**2


def screen(before,fixed,joints):
    pts=before['pts'];shot=before['shot'];mid=shot[1:-1]
    cut=(shot[:-2]!=shot[1:-1])|(shot[1:-1]!=shot[2:])
    a=acceleration(before['steel'],200);b=acceleration(fixed['steel'],200)
    mag=np.linalg.norm(a,axis=-1)
    rough=np.linalg.norm(a-coherent(a,mid),axis=-1)
    native=acceleration(before['steel'][::4],50)
    native_noise=np.linalg.norm(native-coherent(native,shot[4:-4:4],7),axis=-1)
    feet=(rough.max(-1)>65)&(mag.max(-1)>80)
    feet[3::4]|=(native_noise.max(-1)>40)&(np.linalg.norm(native,axis=-1).max(-1)>60)
    feet|=((mag-np.linalg.norm(b,axis=-1)).max(-1)>60)&(rough.max(-1)>24)
    ja=acceleration(joints,200)
    jne=np.linalg.norm(ja-coherent(ja,mid),axis=-1)
    body=jne>125.
    ca=acceleration(before['com'],200)
    cn=np.linalg.norm(ca-coherent(ca,mid),axis=-1)
    cm=(np.linalg.norm(ca,axis=-1)>30)&(cn>13)
    # Exclude projection jumps at cuts from classification. Bridge no gap in PTS.
    hit=(feet.any(1)|body.any(1)|cm)&~cut
    hit &= pts[1:-1]>round(23.96*12800)
    indices=np.flatnonzero(hit)
    groups=np.split(indices,np.where(np.diff(indices)>90)[0]+1)
    windows=[]
    for rows in groups:
        if not len(rows):continue
        strength=np.maximum(rough.max((1,2)),jne.max(1))
        worst=rows[np.argmax(strength[rows])]
        windows.append(dict(first=int(pts[rows[0]+1]),last=int(pts[rows[-1]+1]),
            worst=int(pts[worst+1]),hits=len(rows),feet=np.where(feet[rows].any(0))[0].tolist(),
            joints=np.where(body[rows].any(0))[0].tolist(),com=bool(cm[rows].any()),
            shoe_hf_max=float(rough[rows].max()),joint_hf_max=float(jne[rows].max())))
    return windows


def metrics(x):
    x=np.asarray(x)
    return dict(n=int(x.size),p95=float(np.percentile(x,95)),p99=float(np.percentile(x,99)),max=float(x.max()))


def impulse_windows(data):
    """Locate excursions visible at both 40 ms and 120 ms widths on the same 400 Hz FK samples."""
    clock=data['pts'][1:-1];shots=data['shot'][1:-1]
    masks={}
    for key,level in (('joints',45.),('steel',17.),('com',3.5)):
        acc=acceleration(data[key],400)
        short=np.linalg.norm(acc-coherent(acc,shots,17),axis=-1)
        long=np.linalg.norm(acc-coherent(acc,shots,49),axis=-1)
        masks[key]=(short>level)&(long>1.4*level)&(np.linalg.norm(acc,axis=-1)>1.2*level)
    feet=masks['steel'].any(-1);body=masks['joints'];com=masks['com']
    hit=(feet.any(1)|body.any(1)|com)&(data['shot'][2:]==data['shot'][:-2])&(clock>306688)
    indices=np.flatnonzero(hit)
    return [dict(first=int(clock[g[0]]),last=int(clock[g[-1]]),hits=len(g),feet=np.where(feet[g].any(0))[0].tolist(),
                 joints=np.where(body[g].any(0))[0].tolist(),com=bool(com[g].any())) for g in
            np.split(indices,np.where(np.diff(indices)>90)[0]+1) if len(g)]


def residual_windows(current,current_joints,initial):
    """Re-screen the updated curve at 400 Hz, retaining the first-pass regions for source and contact checks."""
    t=current['pts'][1:-1];shot=current['shot'][1:-1];a=acceleration(current['steel'],400)
    cm=acceleration(current['com'],400)
    feet=(np.linalg.norm(a-coherent(a,shot,49),axis=-1).max(-1)>45)&(np.linalg.norm(a,axis=-1).max(-1)>65)
    cm=np.linalg.norm(cm-coherent(cm,shot,49),axis=-1)>9
    mid=acceleration(current_joints,200);h=np.linalg.norm(mid-coherent(mid,shot[1::2]),axis=-1)
    body=np.zeros((len(t),22),bool)
    body[1::2]=h>100
    body[1::2,18:22]|=h[:,18:22]>38
    for w in initial:
        ix=np.flatnonzero((t>=w['first'])&(t<=w['last']))
        feet[np.ix_(ix,w['feet'])]=True
        body[np.ix_(ix,w['joints'])]=True
        if w['com']:cm[ix]=True
    for lo,hi,foot in [(29.04,29.26,0),(76.68,76.92,1),(158.74,159.42,0),(175.54,175.92,0),(177.44,177.64,0)]:
        feet[(t>=round(lo*12800))&(t<=round(hi*12800)),foot]=True
    ix=np.flatnonzero((feet.any(1)|body.any(1)|cm)&(t>round(23.96*12800))&(current['shot'][:-2]==current['shot'][2:]))
    groups=np.split(ix,np.where(np.diff(ix)>180)[0]+1)
    return [dict(first=int(t[g[0]]),last=int(t[g[-1]]),hits=len(g),feet=np.where(feet[g].any(0))[0].tolist(),
        joints=np.where(body[g].any(0))[0].tolist(),com=bool(cm[g].any())) for g in groups if len(g)]


def knot_probe(ref):
    """Symmetric 0.5 ms acceleration stencil at interior knots and at span midpoints."""
    from calibration.program_tracking.body_tracking.skate_physics import fk_state
    from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry
    from joint_source_objective import material_points
    k=np.unique(ref.absolute_curve.knots)
    q=np.unique(np.round(np.r_[k,(k[:-1]+k[1:])/2],11))
    h=.00025
    q=q[(q>=ref.times[0]+h)&(q<=ref.times[-1]-h)]
    mass=ContinuousMassGeometry(ref);mat=material_points(ref.binding)[[3,4]]
    c=[];bl=[];body=[]
    for a in range(0,len(q),200):
        clock=q[a:a+200,None]+h*np.arange(-1,2)
        fk=fk_state(ref,ref.at(clock.ravel()),np.zeros((clock.size,69)))
        centres,_=mass.from_pose(fk)
        steel=(fk['O'][:,:,None]+np.einsum('nfij,kj->nfki',fk['R'],mat))*ref.binding.ratio
        for y,table in [(mass.com(centres),c),(steel,bl),(fk['native_world']*ref.binding.ratio,body)]:
            table.append(np.linalg.norm(np.diff(y.reshape(len(clock),3,*y.shape[1:]),n=2,axis=1)[:,0]/h**2,axis=-1))
    return dict(seconds=q+ref.p['pts'][0]/12800,com=np.concatenate(c),steel=np.concatenate(bl),joints=np.concatenate(body))


def dense_paths(ref,rate):
    from calibration.program_tracking.body_tracking.skate_physics import fk_state,batch_features
    from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry
    from joint_source_objective import material_points
    stride=rate//50;times=np.arange((len(ref.times)-1)*stride+1)/rate
    mass=ContinuousMassGeometry(ref);materials=material_points(ref.binding)[[3,4]]
    rows=[]
    for start in range(0,len(times),384):
        s=times[start:start+384];fk=fk_state(ref,ref.at(s),np.zeros((len(s),69)))
        centers,_=mass.from_pose(fk)
        steel=(fk['O'][:,:,None]+np.einsum('nfij,kj->nfki',fk['R'],materials))*ref.binding.ratio
        f=batch_features(ref.binding,fk['R'],fk['O']);use=np.isin(f['semantics'],['runner','toe_pick'])
        rows.append((mass.com(centers),steel,f['height'][:,:,use].min(-1),fk['native_world']*ref.binding.ratio,fk['O']*ref.binding.ratio))
    return dict(zip(('com','steel','height','joints','origin'),map(np.concatenate,zip(*rows))))


def evidence(programme,work,parent,folder):
    import json
    from source_review import whole_skate_observations
    from joint_refit_review import metrics as full_stats
    with np.load(parent/'body_observations.npz') as ledger:
        ids=ledger['model_joint_ids'];target=ledger['uv'];valid=ledger['use'];pts=ledger['pts']
    with np.load(folder/'joint_source_measurements.npz') as z:
        uv=z['uv'];shoe=z['shoe']
    with np.load(work/'input/shoe_occlusion_source.npz') as z:
        np.testing.assert_array_equal(pts,z['source_pts'])
        good=(z['role']==1)&z['visible']&~z['partial_boundary']&(z['source_pair_overlap']<.12)[:,None]
        dirs=np.stack([np.cos(np.arange(12)*np.pi/6),np.sin(np.arange(12)*np.pi/6)],1)
        ext=(np.nan_to_num(z['region'])@dirs.T).max(-2)
    for r in json.loads(whole_skate_observations(programme).read_text('utf8')).get('source_outline_review_exclusions',[]):
        if 'foot' in r and 'pts' in r:good[pts==r['pts'],r['foot']]=False
    outline=abs((shoe[:,:,7:]@dirs.T).max(-2)-ext).mean(-1)
    d=np.linalg.norm(uv[np.arange(len(pts))[:,None],ids]-target,axis=-1)
    rows=json.loads((programme/'fit_v11/acceleration_pixels_1119.json').read_text('utf8'))['rows']
    ii=np.searchsorted(pts,[r['pts'] for r in rows]);ff=[r['feature'] for r in rows]
    q=shoe[ii,0,ff];bb=np.array([r['box_px'] for r in rows]);err=np.linalg.norm(q-np.clip(q,bb[:,0],bb[:,1]),axis=-1)
    check=np.array([r['role']=='check' for r in rows]);focus=pts[ii]==373248
    rim=json.loads((programme/'fit_v11/turn_boot_1119.json').read_text('utf8'))['rows']
    ir=np.searchsorted(pts,[r['pts'] for r in rim]);limits=np.array([r['box_px'] for r in rim])
    collar=shoe[ir,0,6];rimerr=np.linalg.norm(collar-np.clip(collar,limits[:,0],limits[:,1]),axis=-1)
    held=np.array([r['role']=='check' for r in rim]);centre=pts[ir]==373248
    contacts=json.loads((programme/'fit_v11/spin_pair_pixels_1119.json').read_text('utf8'))['records']
    markers={}
    for t0 in (159.08,175.72):
        rr=[r for r in contacts if r['pts']==round(t0*12800)]
        b=np.array([r['box_px'] for r in rr]);x=np.array([shoe[np.searchsorted(pts,r['pts']),0,r['feature']-17] for r in rr])
        markers[str(t0)]=np.linalg.norm(x-np.clip(x,b[:,0],b[:,1]),axis=-1).tolist()
    prior=json.loads((programme/'fit_v11/sitspin_pixels_1119.json').read_text('utf8'))['records']
    b=next(x['box_px'] for x in prior if x['pts']==2249216 and x['feature']==20)
    x=shoe[np.searchsorted(pts,2249216),0,3];markers['175.72_original_tail_box']=float(np.linalg.norm(x-np.clip(x,*b)))
    return dict(body_source_px=full_stats(d[valid]),knee_source_px=full_stats(d[valid&np.isin(ids,[13,14])]),
        whole_shoe_source_px=full_stats(outline[good]),focus_shoe_outline_px=float(outline[np.searchsorted(pts,373248),0]),
        focus_ends_box_px=err[focus].tolist(),focus_image_points_px=q[focus].tolist(),
        fit_box_px=full_stats(err[~check]),check_box_px=full_stats(err[check]),prior_boxes_px=markers,
        collar_focus_px=collar[centre][0].tolist(),collar_focus_box_error_px=float(rimerr[centre][0]),
        collar_fit_px=full_stats(rimerr[~held]),collar_check_px=full_stats(rimerr[held])),uv,shoe


def audit(a):
    import json
    from PIL import Image,ImageDraw,ImageFont
    from compare import bind
    from source_review import SourceVideo,digest
    from limb_support_review import contact_path
    from joint_refit_review import metrics as full_stats
    report=dict(source_seconds=[22.12,188.68],exposures=8329,scene='lane4_side_1118',camera='s14_boards_1118',stature_cm=153.)
    doc=json.loads((a.programme/'s14_boards_1118.json').read_text('utf8'))
    report['source_sha256']=doc['source']['sha256']
    broad=json.loads((a.work/'residual_screen.json').read_text('utf8'))['windows']
    brief=json.loads((a.work/'impulse_screen.json').read_text('utf8'))['windows']
    windows=[('trajectory',w) for w in broad]+[('subframe',w) for w in brief]
    report['passes']={'trajectory':len(broad),'subframe':len(brief)}
    with np.load(a.output/'candidate.npz') as candidate:
        fit_meta=json.loads(str(candidate['joint_source_fit_json']))
    if fit_meta.get('coupled'):
        coupled=json.loads((a.work/'coupled_screen.json').read_text('utf8'))['windows']
        windows.extend(('coupled',w) for w in coupled)
        report['passes']['coupled']=len(coupled)
    report['interval_count']=len(windows)
    arrays=[];views=[];bench=[]
    for name,folder in [('previous',a.parent),('revised',a.output)]:
        raw=np.load(a.work/(name+'_full400.npz'));h=digest(folder/'candidate.npz')
        assert str(raw['candidate'])==h
        dat={k:raw[k] for k in raw.files};arrays.append(dat)
        results={}
        for hz in (50,200,400):
            st=400//hz
            data={k:v[::st] for k,v in dat.items() if k!='candidate'}
            results[str(hz)]=sample_summary(data,hz)
        photo,uv,shoe=evidence(a.programme,a.observations,a.parent,folder);views.append((uv,shoe))
        pts=dat['pts'];j=np.where(pts==373248)[0][0]
        def acc(y,h=8):
            return np.linalg.norm((y[j+h]+y[j-h]-2*y[j])*(400/h)**2,axis=-1)
        focus=dict(steel_mps2=acc(dat['steel'][:,0]).tolist(),origin_mps2=float(acc(dat['origin'][:,0])),
            rotational_contribution_mps2=acc(dat['steel'][:,0]-dat['origin'][:,0,None]).tolist(),
            com_mps2=float(acc(dat['com'])),endpoint_height_mm=(1000*dat['steel'][j,0,:,2]).tolist(),contact_mm=float(dat['height'][j,0]*1000))
        knot=np.load(a.work/(name+'_knots.npz'));assert str(knot['candidate'])==h
        pk={}
        for k in ('steel','com','joints'):
            x=knot[k];idx=np.unravel_index(x.argmax(),x.shape);pk[k]=dict(max=float(x[idx]),seconds=float(knot['seconds'][idx[0]]),component=list(map(int,idx[1:])))
        ref,cam,info,_,_=bind(a.prepared,folder/'source.json',folder/'candidate.npz')
        assert list(pts[::8])==list(ref.p['pts']);assert info['state_sha256']==json.loads((a.programme/'fit_v11/body_spin_pair_1119.json').read_text('utf8'))['camera_sha256']
        contacts={}
        for lo,hi,f in [(29.10,29.26,0),(76.68,76.92,1),(158.74,159.42,0),(175.54,175.92,0),(177.44,177.64,0)]:
            contacts[str(lo)]=contact_path(ref,dict(start_pts=round(lo*12800),end_pts_inclusive=round(hi*12800),foot=f),400)
        with np.load(folder/'candidate.npz') as z:
            receipt=json.loads(str(z['joint_source_fit_json']))
        report[name]=dict(candidate=h,camera_sha256=info['state_sha256'],native_exposures=8329,
            dense_samples=len(pts),regular_samples=results,knot_centred_probe=pk,knot_probe_points=len(knot['seconds']),
            focus=focus,source=photo,contacts_400hz=contacts,opening=receipt['contact'],short_excursions=impulse_windows(dat))
        bench.append((acceleration(dat['steel'],400),acceleration(dat['com'],400),acceleration(dat['joints'],400)))
    clock=arrays[0]['pts'];report['source_pts']=[int(clock[0]),int(clock[-1])]
    np.testing.assert_array_equal(clock,arrays[1]['pts'])
    shot=arrays[0]['shot'];report['shots']=list(map(str,dict.fromkeys(shot)))
    report['windows']=[]
    for pass_name,w in windows:
        lo=w['first'];hi=w['last'];use=(clock[1:-1]>=lo-256)&(clock[1:-1]<=hi+256)&(shot[2:]==shot[:-2])
        vals=[dict(steel=float(np.linalg.norm(b[0][use],axis=-1).max()),com=float(np.linalg.norm(b[1][use],axis=-1).max()),
                   joints=float(np.linalg.norm(b[2][use],axis=-1).max())) for b in bench]
        report['windows'].append(dict(pass_name=pass_name,seconds=[lo/12800,hi/12800],before_mps2=vals[0],after_mps2=vals[1],feet=w['feet'],joints=w['joints']))
    report['focus_times']=[]
    for sec in (24.02,29.16,34.3475,48.745,76.8,81.08,81.12,103.12,117.60,130.98,151.72,159.08,175.585,175.72,176.425,177.54,177.88,178.06,182.82):
        row=dict(seconds=sec)
        for label,b in zip(('before','after'),bench):
            i=np.flatnonzero(clock[1:-1]==round(sec*12800))[0]
            row[label]=dict(steel_mps2=np.linalg.norm(b[0][i],axis=-1).tolist(),com_mps2=float(np.linalg.norm(b[1][i])),joints_mps2=np.linalg.norm(b[2][i],axis=-1).tolist())
        report['focus_times'].append(row)
    report['protected']={}
    for sec in (159.08,175.72,177.54):
        i=np.flatnonzero(clock==round(sec*12800))[0];j=i//8
        report['protected'][str(sec)]=dict(maximum_steel_world_mm=float(np.linalg.norm((arrays[1]['steel']-arrays[0]['steel'])[i],axis=-1).max()*1000),
              maximum_body_world_mm=float(np.linalg.norm((arrays[1]['joints']-arrays[0]['joints'])[i],axis=-1).max()*1000),
              maximum_shoe_source_px=float(np.linalg.norm(views[0][1][j]-views[1][1][j],axis=-1).max()),
              left_knee_source_shift_px=float(np.linalg.norm(views[0][0][j,13]-views[1][0][j,13])))
    for k in ('steel','com','joints','height'):
        opening=clock<=306688
        np.testing.assert_array_equal(arrays[0][k][opening],arrays[1][k][opening])
    same=np.max(abs(arrays[0]['joints'][::8]-arrays[1]['joints'][::8]),axis=(1,2))<1e-11
    same&=np.max(abs(arrays[0]['steel'][::8]-arrays[1]['steel'][::8]),axis=(1,2,3))<1e-11
    report['changed_native_frames']=int((~same).sum())
    # Cross-check the published native result directly, independently of the spline sampler.
    with np.load(a.output/'result.npz') as z:
        np.testing.assert_array_equal(z['source_pts'],clock[::8])
        np.testing.assert_allclose(z['com_world_mid'],arrays[1]['com'][::8],atol=2.e-10)
        np.testing.assert_allclose(z['skate_origin_world_mid'],arrays[1]['origin'][::8],atol=2.e-10)
        from joint_source_objective import material_points
        mats=material_points(ref.binding)[[3,4]]*ref.binding.ratio
        xyz=z['skate_origin_world_mid'][:,:,None]+np.einsum('nfij,kj->nfki',z['skate_R_world_mid'],mats)
        np.testing.assert_allclose(xyz,arrays[1]['steel'][::8],atol=2.e-10)
    with np.load(a.parent/'candidate.npz') as p,np.load(a.output/'candidate.npz') as q:
        for key in ('relative_skate_rotation_controls','absolute_rotation_edge_reference_quaternion','programme_double_support_json','fitted_programme_body_scale','fixed_boot_geometry_json'):
            np.testing.assert_array_equal(p[key],q[key])
    report['fixed_153_focus_mps2']=float(np.linalg.norm(np.diff(np.load(a.work/'fixed_200.npz')['steel'][::4],n=2,axis=0)*2500,axis=-1)[351,0,1])
    (a.output/'trajectory_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf8')
    rd=SourceVideo(doc['source']['path'],(1,12800))
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    sheet=Image.new('RGB',(250*3,9*132),'#232728');draw=ImageDraw.Draw(sheet)
    for i,sec in enumerate((29.08,29.10,29.12,29.14,29.16,29.18,29.2,29.22,29.24)):
        stamp=round(sec*12800);idx=np.searchsorted(clock[::8],stamp);raw=Image.fromarray(rd.read(stamp))
        both=np.vstack([v[1][idx,0,7:] for v in views]);lo=both.min(0);hi=both.max(0);mid=(lo+hi)/2;ww=max(134.,np.ptp(both[:,0])+32,(np.ptp(both[:,1])+18)*250/108);hh=ww*108/250
        box=tuple(np.rint(np.r_[mid-[ww/2,hh/2],mid+[ww/2,hh/2]]).astype(int))
        for col,title in enumerate(('原片','修复前','修复后')):
            frame=raw.copy()
            if col:
                from scipy.spatial import ConvexHull
                v=views[col-1][1][idx,0];f=ImageDraw.Draw(frame);h=ConvexHull(v[7:]).vertices
                f.line(list(map(tuple,v[7:][np.r_[h,h[0]]])),fill='#1bc6a3',width=1)
                f.line(list(map(tuple,v[[3,4]])),fill='#f04a2d',width=2)
            x=250*col;y=i*132;draw.text((x+4,y+2),f'{sec:.2f} 秒  {title}',font=font,fill='white')
            sheet.paste(frame.crop(box).resize((250,108)),(x,y+24))
    rd.close();sheet.save(a.output/'left_blade_2916.png')
    return report


def sample_summary(data,hz):
    t=data['pts'];shot=data['shot'];ok=(shot[2:]==shot[:-2]);ok3=shot[3:]==shot[:-3]
    out={}
    for k in ('com','steel','joints','origin'):
        y=data[k];ac=acceleration(y,hz);mag=np.linalg.norm(ac,axis=-1)
        jv=np.linalg.norm(np.diff(ac,axis=0)*hz,axis=-1)
        ix=np.unravel_index(mag[ok].argmax(),mag[ok].shape)
        ij=np.unravel_index(jv[ok3].argmax(),jv[ok3].shape)
        out[k]=dict(acceleration=metrics(mag[ok]),jerk=metrics(jv[ok3]),peak_seconds=float(t[np.flatnonzero(ok)[ix[0]]+1]/12800),
            component=list(map(int,ix[1:])),jerk_peak_seconds=float(t[np.flatnonzero(ok3)[ij[0]]+3]/12800),
            high_frequency=metrics(np.linalg.norm(ac-coherent(ac,shot[1:-1],2*round(.06*hz)+1),axis=-1)[ok]),cut_stencils=metrics(mag[~ok]))
        if hz==400:
            out[k]['short_excursion_mps2']=metrics(np.linalg.norm(ac-coherent(ac,shot[1:-1],17),axis=-1)[ok])
    return out


if __name__=='__main__':
    import argparse
    from pathlib import Path
    ap=argparse.ArgumentParser()
    for key in ('parent','output','programme','work','prepared','observations'):
        ap.add_argument('--'+key,type=lambda x:Path(x).resolve(),required=True)
    audit(ap.parse_args())
