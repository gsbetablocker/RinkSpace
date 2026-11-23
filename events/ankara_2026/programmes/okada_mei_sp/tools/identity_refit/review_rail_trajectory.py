"""Read both sides of each visible runner against the original programme pixels."""
import cv2
import numpy as np
from scipy.signal import find_peaks

from fit_rail_trajectory import END_READBACK, OPENING, STEEL_READBACK, original_marks
from rail_source_fit import OUT,PARENT,geometry,log
from runner_image_review import digest,write
from joint_review import SourceVideo,meta


def quantiles(a):
    a=np.asarray(a);a=a[np.isfinite(a)]
    if not len(a):return dict(count=0)
    return dict(count=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(a.max()))


def intervals(mask):
    transitions=np.diff(np.r_[False,mask,False].astype('i1'))
    return zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1))


def excursions(values,quality,pts,shot,length,support):
    rows=[]
    for f in range(2):
        for k,name in enumerate(('rear','middle','front')):
            valid=quality[:,f,k]>.23
            for s in dict.fromkeys(shot):
                for lo,hi in intervals(valid&(shot==s)):
                    if hi-lo<6:continue
                    e=values[lo:hi,f,k]
                    limit=np.maximum(4.,.035*length[lo:hi,f])
                    for sign in (1,-1):
                        peaks,z=find_peaks(sign*e,height=limit,prominence=limit,width=1.5,wlen=41)
                        for j,kp in enumerate(peaks):
                            i=int(lo+kp)
                            rows.append(dict(time=float(pts[i]/12800),frame=i,foot=f,station=name,
                                             support=bool(support[i,f]),normal_error_px=float(values[i,f,k]),
                                             return_px=float(z['prominences'][j]),direction='toward_boot' if sign==1 else 'outward'))
    return sorted(rows,key=lambda a:-a['return_px'])


def all_departures(values,quality,pts,shot,length):
    """Also retain sustained and interrupted errors with no measurable return."""
    rows=[]
    threshold=np.maximum(4.,.035*length)[:,:,None]
    above=(quality>.23)&(abs(values)>threshold)
    for f in range(2):
        for s in dict.fromkeys(shot):
            for lo,hi in intervals(above[:,f].any(1)&(shot==s)):
                masked=np.where(above[lo:hi,f],abs(values[lo:hi,f]),0)
                i,k=np.unravel_index(masked.argmax(),masked.shape)
                rows.append(dict(foot=f,first=float(pts[lo]/12800),last=float(pts[hi-1]/12800),
                                 peak=float(pts[lo+i]/12800),station=('rear','middle','front')[k],
                                 signed_px=float(values[lo+i,f,k])))
    return sorted(rows,key=lambda a:-abs(a['signed_px']))


def draw(folder,source,base,actual,reads,frames,name):
    rows=[]
    for i,f in frames:
        pts=base['pts'][i];raw=source.read(int(pts))[:,:,::-1].copy()
        line=actual['line'][i,f];target=reads['target'][i,f];old=base['line'][i,f]
        xy=np.concatenate([line,old,target]);lo=xy.min(0);hi=xy.max(0)
        w=int(np.clip(np.ptp(xy,axis=0).max()+44,114,320));h=w
        x,y=np.clip(np.rint((lo+hi)/2-[w/2,h/2]).astype(int),0,[1920-w,1080-h])
        tile=raw[y:y+h,x:x+w].copy()
        images=[]
        for track in (None,old,line,target):
            im=tile.copy()
            if track is not None:
                cv2.polylines(im,[(track-[x,y]).round().astype('i4')],False,(70,232,60),1,cv2.LINE_AA)
            im=cv2.resize(im,(126,126))
            cv2.putText(im,f'{pts/12800:.2f} {"RL"[1-f]}',(2,13),0,.40,(0,0,0),2)
            cv2.putText(im,f'{pts/12800:.2f} {"RL"[1-f]}',(2,13),0,.40,(255,255,255),1)
            images.append(im)
        rows.append(np.hstack(images))
    if rows:cv2.imwrite(str(folder/name),np.vstack(rows))


def review(folder=OUT,previous=PARENT):
    source_folder=OUT
    with np.load(source_folder/'raw_profiles.npz') as z:
        base={k:z[k] for k in ('pts','line','length','shot','normal','parent')}
    if previous!=PARENT:
        with np.load(previous/'rail_review_series.npz') as z:
            np.testing.assert_array_equal(z['pts'],base['pts'])
            base.update(line=z['current_line'],parent=str(z['model']))
            assert base['parent']==digest(previous/'candidate.npz')
    with np.load(source_folder/'rail_readings.npz') as z:read=dict(z)
    with np.load(source_folder/'turned_steel.npz') as z:
        turned_uv=z['target'];turned=z['weight']>0
    with np.load(PARENT/'modes.npz') as z:support=z['conditional_foot']
    key=digest(folder/'candidate.npz')
    actual=geometry(folder)
    np.testing.assert_array_equal(actual['pts'],base['pts'])
    pts=actual['pts'];target=read['target'];normal=read['normal'];sample=[2,12,22]
    quality=read['weight'][:,:,[0,2,4]]
    report=dict(previous_sha256=str(base['parent']),model_sha256=key,source_exposures=len(pts),
                source_seconds=(pts[[0,-1]]/12800).tolist(),measured_foot_exposures=(quality.max(2)>.23).sum(0).tolist(),
                definition='Signed error is the visible ice-facing boundary minus the projected runner along its outward image normal. Excursions require a return on both sides within 41 exposures, a peak and prominence above max(4 px, 3.5% projected runner length), width at least 1.5 exposures. Only uninterrupted same-shot, observed spans count. Each foot and station is counted separately.')
    result={}
    for tag,g in [('previous',base),('current',actual)]:
        # Nearest material on the projected polyline permits real tangential glide.
        seg=np.diff(g['line'],axis=2);delta=target[:,:,sample,None]-g['line'][:,:,None,:-1]
        alpha=np.clip((delta*seg[:,:,None]).sum(-1)/(seg*seg).sum(-1)[:,:,None].clip(.00001),0,1)
        difference=delta-seg[:,:,None]*alpha[...,None]
        which=(difference*difference).sum(-1).argmin(-1)
        ii,ff,kk=np.indices(which.shape)
        residual=(difference[ii,ff,kk,which]*normal[:,:,None]).sum(-1)
        result[tag]=residual
        events=excursions(residual,quality,pts,base['shot'],base['length'],support)
        cases=[]
        for j,marks in enumerate(OPENING):
            i=236+j;line=g['line'][i,1];mx,my=np.asarray(marks).T
            order=np.argsort(line[:,0]);yp=np.interp(mx,line[order,0],line[order,1])
            cases.append(dict(time=float(pts[i]/12800),signed_vertical_gap_px=(my-yp).tolist()))
        report[tag]=dict(opening=cases,whole=quantiles(abs(residual[quality>.23])),
                         support=quantiles(abs(residual[(quality>.23)&support[:,:,None]])),excursions=events,
                         all_over_threshold=all_departures(residual,quality,pts,base['shot'],base['length']))
        crossing=[]
        for sec,f,points,_ in original_marks():
            if f!=1 or not 47.06<=sec<=47.22:continue
            i=int(np.abs(pts/12800.-sec).argmin())
            line=g['line'][i,f];order=np.argsort(line[:,0])
            x,y=np.asarray(points).T
            crossing.append(dict(time=sec,signed_vertical_gap_px=(y-np.interp(x,line[order,0],line[order,1])).tolist()))
        report[tag]['front_skate_47s']=crossing
        observed=turned_uv[turned];model=g['line'][turned][:,[2,22]]
        if len(model):
            ref_dir=observed[:,1]-observed[:,0];direction=model[:,1]-model[:,0]
            angle=np.rad2deg(np.arccos(((ref_dir*direction).sum(-1)/
                    (np.linalg.norm(ref_dir,axis=-1)*np.linalg.norm(direction,axis=-1)).clip(.001)).clip(-1,1)))
            report[tag]['turned_steel']=dict(endpoint_px=quantiles(np.linalg.norm(model-observed,axis=-1)),
                        directed_angle_deg=quantiles(angle),foot_exposures=turned.sum(0).tolist(),
                        exposures=[dict(time=float(pts[i]/12800),foot=int(f),angle_deg=float(ang))
                                   for (i,f),ang in zip(np.argwhere(turned),angle)])
    np.savez_compressed(folder/'rail_review_series.npz',pts=pts,model=key,weight=quality,normal=normal,
                        current_line=actual['line'],previous_line=base['line'],**result)
    write(folder/'rail_review.json',report)
    reader=SourceVideo(meta['source']['path'],(1,12800))
    for tag in ('previous','current'):
        chosen=[]
        for item in report[tag]['excursions']:
            i,f=item['frame'],item['foot']
            if all(abs(i-j)>15 or side!=f for j,side in chosen):chosen.append((i,f))
            if len(chosen)==24:break
        for k in range(0,len(chosen),8):draw(folder,reader,base,actual,read,chosen[k:k+8],f'{tag}_peaks_{k}.jpg')
    draw(folder,reader,base,actual,read,[(i,1) for i in range(236,250,2)],'opening_review.jpg')
    reader.close()
    notes=[
        (27.50,'right','自由脚转向镜头，有运动模糊，末端可估读，刃中缺少独立边界。'),
        (80.20,'right','鞋由迎面转为侧视。末端可见，冰上的横向反光与钢段斜率不同。该帧人工坐标留作回读。'),
        (116.82,'right','竖起的自由刀只露出一条窄钢段。前后曝光参与拟合，本曝光的人工坐标留作回读。'),
        (120.58,'left','暗色钢刃及下方拖影有两条可取的边，另按原片三个位置复读钢刃。'),
        (154.54,'left','双刀接近。外侧窄钢段和旁边的刀架可分别辨认，连续三帧重新量了外侧钢段。'),
        (157.50,'left','支撑鞋迎面，端部可见，刀尾在鞋后。'),
        (158.44,'left','支撑鞋由侧面转向镜头，能定位鞋头下方的短钢段。'),
        (164.88,'right','右鞋翻转至双手附近，前后帧能辨认钢架，中间曝光有明显运动模糊。'),
        (183.94,'left','高举的鞋与横栏重叠，背景的长边界贯穿鞋外。'),
        (188.34,'right','鞋头下方露出短钢段，后段被鞋自身挡住。'),
        (180.26,'left','手臂与鞋相交，宽拖影和前景交界进入自动读线；该时刻自动偏差保留。')]
    band=[]
    for sec,f,marks,_ in STEEL_READBACK:
        i=int(np.abs(pts/12800.-sec).argmin());line=actual['line'][i,f];v=np.diff(line,axis=0)
        d=np.array(marks)[:,None]-line[None,:-1]
        a=((d*v).sum(-1)/np.maximum(.001,(v*v).sum(-1))).clip(0,1)
        err=np.linalg.norm(d-a[...,None]*v,axis=-1).min(1)
        band.append(dict(seconds=sec,foot=f,kind='visible steel, point-to-curve',px=err.tolist()))
    for sec,f,x,y in END_READBACK:
        i=int(np.abs(pts/12800.-sec).argmin());line=actual['line'][i,f]
        err=np.linalg.norm(line[line[:,1].argmax()]-[x,y])
        band.append(dict(seconds=sec,foot=f,kind='visible distal section, two-dimensional',px=float(err)))
    write(folder/'source_residual_review.json',dict(model_sha256=key,observations=[
        dict(seconds=sec,assigned=side,finding=note) for sec,side,note in notes],
        remaining_visible_error=dict(steel_and_end_readbacks=band,regression=True,
        returned_excursions=report['current']['excursions'],all_departures_report='rail_review.json')))
    print('rail_review', {tag:dict(opening_max=np.max(abs(np.array([x['signed_vertical_gap_px'] for x in report[tag]['opening']]))),
                  stations=report[tag]['whole'],events=len(report[tag]['excursions'])) for tag in ('previous','current')})


if __name__=='__main__':review()
