"""Register the reconstructed programme with separate cold, visible and conditional measurements."""
from html import escape
import json
from pathlib import Path
import numpy as np
from joint_evidence import WORK,BASE,PREVIOUS,PROGRAM,OBS,digest,write,partition,protocol
from joint_delivery import PUBLIC,FINAL,TOOLS,checked_path
from joint_validation import stat,JUMPS

def read(path):return json.loads(Path(path).read_text('utf8'))
def link(path):return dict(path=str(path),sha256=digest(path))
def num(v):return '—' if v is None else f'{v:.2f}'
def htmltable(names,rows):
    return '<table><thead><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in names)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'

def status_subtitles(video,modes):
    labels=['腾空','左脚支撑','右脚支撑','双脚支撑'];t=modes['pts']/12800
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        visible=z['visible']&(z['role']==1);partial=z['partial_boundary']
    order=modes['contact'].argsort(1)[:,::-1];text=[]
    for i in range(len(t)):
        row=[]
        if 'decision' in modes:
            best=int(modes['decision'][i]);row.append('主判断 '+labels[best])
            if 'conditional_states' in modes:
                alternatives=[labels[k] for k in dict.fromkeys(modes['conditional_states'][i]) if k!=best]
                if alternatives:row.append('备选 '+' / '.join(alternatives))
        for f,name in enumerate(('左','右')):
            if not visible[i,f] and 'rgb_shoe_outline' in modes and modes['rgb_shoe_outline'][i,f]:row.append(name+'鞋有原片自动分割轮廓')
            elif not visible[i,f]:row.append(name+'鞋外缘缺少独立观测')
            elif partial[i,f]:row.append(name+'鞋仅部分边缘可见')
        if 'decision' not in modes and (modes['uncertain_source'][i] or modes['contact'][i].max()<.55):
            row.append('可行支撑解释：'+ ' / '.join(labels[k] for k in order[i,:2]))
        text.append('　'.join(row))
    def stamp(ms):
        sec,ms=divmod(int(ms),1000);m,s=divmod(sec,60);h,m=divmod(m,60);return f'{h:02}:{m:02}:{s:02},{ms:03}'
    for a,b,p in [[t[0],t[-1],video['path']],*video['clips'].values()]:
        ix=np.flatnonzero((t>=a-1e-8)&(t<=b+1e-8));items=[];start=0
        for j in range(1,len(ix)+1):
            if j<len(ix) and text[ix[j]]==text[ix[start]]:continue
            if text[ix[start]]:items.append(f'{len(items)+1}\n{stamp(start*20)} --> {stamp(j*20)}\n{text[ix[start]]}\n')
            start=j
        Path(p).with_suffix('.srt').write_text('\n'.join(items),encoding='utf-8-sig')
def register():
    full=read(WORK/'delivery_whole.json');blind=read(WORK/'blind_held.json');dev=read(WORK/'blind_development.json')
    robust=read(WORK/'subframes.json');choices=read(WORK/'support_branches.json');video=read(WORK/'whole_video.json')
    proximal=read(WORK/'body_visible_held.json');refined=read(WORK/'body_visible_converged_held.json');replay=read(WORK/'replay_check.json')
    assert full['candidate_sha256']==digest(FINAL/'candidate.npz')==video['candidate'];freeze=read(WORK/'freeze.json')
    assert blind['candidate_sha256']==freeze['blind_candidate']
    with np.load(WORK/'whole_rasters.npz') as z:rr=dict(z)
    with np.load(PROGRAM/'flip_feet_1121/all_exposures.npz') as z:oldarc=z['shoe_arc_median_px']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        shots=z['shot_ids'];expected=(z['visible']&(z['role']==1)&(z['boundary_valid'].sum(2)>=8))
    with np.load(FINAL/'modes.npz') as z:modes=dict(z)
    status_subtitles(video,modes)
    with np.load(WORK/'delivery_whole.npz') as z:vals=dict(z)
    with np.load(WORK/'blind_held.npz') as z:hold=dict(z)
    np.testing.assert_array_equal(rr['pts'],modes['pts']);pts=modes['pts'];t=pts/12800
    same=np.isfinite(rr['arc'])&np.isfinite(oldarc).all(0)
    def shoe(ii):
        use=same&ii[:,None]
        return dict(r16=stat(oldarc[0][use]),previous=stat(oldarc[1][use]),joint=stat(rr['arc'][use]),steel=stat(rr['steel'][ii]),
            source_visible=int(expected[ii].sum()),missing_with_source=int((expected&~np.isfinite(rr['arc']))[ii].sum()),body_envelope_iou=stat(rr['iou'][ii]))
    allshoe=shoe(np.ones(len(t),bool));sections={s:shoe(shots==s) for s in np.unique(shots)}
    metrics=dict(all_mesh=allshoe,by_shot=sections,by_jump={name:shoe((t>=a)&(t<=b)) for name,(a,b,_) in video['clips'].items()})
    # A second detector was run only after freeze, on matched same-view replay pixels.
    with np.load(WORK/'replay_sources.npz') as z:
        rt=z['pts']/12800;ruv=z['keypoints'];conf=z['confidence']
    matches=np.load(WORK/'replay_frame_matches.npy');matched={round(row[0]*12800):row for row in matches}
    prior_uv=[]
    for root in [BASE,PREVIOUS,FINAL]:
        with np.load(root/'result.npz') as z:prior_uv.append(z['COCO_uv'])
    secondary={}
    for name,span in replay.items():
        a,b=span['replay_s'];ids=[k for k,q in enumerate(rt) if a<=q<=b and round(q*12800) in matched]
        rows=[matched[round(rt[k]*12800)] for k in ids];x=np.searchsorted(pts,np.rint(np.array(rows)[:,1]*12800))
        _,keep=np.unique(x,return_index=True);x=x[keep];ids=np.asarray(ids)[keep]
        rr0={}
        for part,joints in [('upper',slice(5,11)),('ankles',slice(15,17))]:
            usable=(conf[ids,joints]>.65)&np.isfinite(ruv[ids,joints]).all(-1)
            error=[stat(np.linalg.norm(uv[x,joints]-ruv[ids,joints],axis=-1)[usable]) for uv in prior_uv]
            rr0[part]=dict(zip(['r16','previous','joint'],error))
        secondary[name]=dict(exposures=len(x),**rr0)
    metrics['secondary_pose_detector_replay']=secondary
    heldwindows=[];test,_=partition(t,protocol())
    for a,b in sorted(protocol()['test_s']):
        on=(t>=a)&(t<=b)
        heldwindows.append(dict(start=a,end=b,shot=str(shots[on][0]),n=int(on.sum()),
            predicted_ankles=stat(hold['joint_error'][on,15:]),full_ankles=stat(vals['joint_error'][on,15:]),
            predicted_shoes=stat(hold['shoe_arc'][on]),full_shoes=stat(rr['arc'][on]),
            predicted_steel=stat(hold['visible_steel'][on]),full_steel=stat(rr['steel'][on])))
    metrics['protected']=heldwindows;metrics['restored_held']=dict(ankles=stat(vals['joint_error'][test,15:]),upper=stat(vals['joint_error'][test,5:11]),shoes=stat(rr['arc'][test]),steel=stat(rr['steel'][test]))
    metrics['masked_feet']={k:dict(ankles=r['ankles']['joint'],shoe=r['visible_shoe_arc_px']['joint'],steel=r['visible_steel_px']) for k,r in [('full_blackout',blind),('proximal_visible',proximal),('same_objective_converged',refined)]}
    disputed=[48.08,48.10,48.14,48.18,48.76,48.78,48.80,48.82,48.84]
    metrics['examples']=[dict(source_seconds=q,original_detector_ankles=vals['joint_error'][i,15:].round(2).tolist(),
        associated_ankles=vals['source_associated_ankles'][i].round(2).tolist(),shoe_arc_median_px=[None if not np.isfinite(v) else round(float(v),2) for v in rr['arc'][i]],
        leg_swap_weight=round(float(modes['identity'][i,1]),4),states=modes['contact'][i].round(4).tolist()) for q in disputed for i in [np.abs(t-q).argmin()]]
    # Raw manual samples read on the original before this fit. Included in the full-data objective.
    import sys
    sys.path.insert(0,str(PREVIOUS))
    from render_review import Model
    from observe import traces
    model=Model(FINAL);manual=[]
    for q,points in traces.items():
        i=int(np.searchsorted(pts,round(float(q)*12800)));mask=model.masks([i])[0];obs=np.asarray(points)
        y=[np.flatnonzero(mask[:,int(x)]==5) for x in obs[:,0]]
        signed=[int(v.max()-yy) if len(v) else None for v,yy in zip(y,obs[:,1])]
        manual.append(dict(t=q,n=len(y),visible_columns=sum(d is not None for d in signed),right_bottom_minus_observed_y_px=signed))
    metrics['original_profile_reconstruction']=manual
    write(WORK/'review_metrics.json',metrics)
    def median(item):return num(item.get('median'))
    def p95(item):return num(item.get('p95'))
    def pair(item):return median(item)+' / '+p95(item)
    data=[]
    for title,k in [('上肢关节','upper'),('膝','knees'),('踝','ankles')]:
        x=full[k];data.append([title,pair(x['r16']),pair(x['previous']),pair(x['joint']),pair(blind[k]['joint'])])
    data.append(['同脚鞋外轮廓',pair(allshoe['r16']),pair(allshoe['previous']),pair(allshoe['joint']),pair(blind['visible_shoe_arc_px']['joint'])])
    data.append(['可见钢刃材料点','—','—',pair(allshoe['steel']),pair(blind['visible_steel_px'])])
    body='<h1>冈田芽衣短节目 · 全节目人体与鞋刀联合复核</h1><p>原片 22.120–188.680 秒，9 个镜头，8,329 次真实曝光。每个像素误差按原始 1920×1080 画面计算。录像使用各自画面左上的原片时间。</p>'
    body+='<h2>原片回投</h2><p><a href="delivery/whole_programme_reprojection.mp4">全节目原片与回投</a>　<a href="held_original_predictions.mp4">连续预留段，原片／盲预测／恢复观测</a>　<a href="delivery/START_REFITTED_3D.cmd">本地三维入口</a>　<a href="delivery/QUERY_BLADES.cmd">按原片时间查询双刀</a></p><p>'+'　'.join('<a href="delivery/'+j+'_reprojection.mp4">'+j+'</a>' for j in video['clips'])+'</p><p><a href="3F_examples.png">3F 指定曝光，原片／上一版／本次</a></p>'
    body+='<h2>可见人体与材料</h2><p>表内为中位数 / 第 95 百分位，单位为原片像素。鞋外缘逐曝光做深度遮挡后，以物理脚号比较原片可见轮廓到投影边缘的距离。钢刃只在有原片材料读数并且投影可见时统计。人体点来自原片跟踪，局部有误标。</p>'+htmltable(['观测','R16','上一版','全量重建','预留段盲预测'],data)
    conflicts=read(WORK/'ankle_disagreements.json');direct=read(WORK/'named_material_check.json')['scores']['fixed_side_direct_material_points']
    body+='<p>原检测踝点和模型相距超过 50 像素的共有 '+str(conflicts['count'])+' 个足次。<a href="ankle_outliers.jpg">冲突最大的八个分离时刻</a>并列原片、网格和检测点；<a href="ankle_disagreements.json">完整冲突清单</a>保留脚号及可见性。182.820 秒的检测把踝点落在裙摆，118.580 秒的检测落在伸出小腿上，另有拿错脚号的曝光。</p>'
    body+='<p>在直接标出同一只脚材料名称的 '+str(direct['joint']['n'])+' 个观测上，当前主解误差为 '+pair(direct['joint'])+' 像素，上一版为 '+pair(direct['previous'])+'。该测量检查鞋头、鞋跟或刀端能否对上同名材料；外缘距离可以小得多。<a href="named_material_check.json">材料语义逐项复核</a></p>'
    body+='<h2>九个镜头</h2><p><a href="programme_nine.jpg">九镜头原片与网格实图</a>，每个镜头选鞋外缘误差接近该镜头第 95 百分位的曝光。</p>'+htmltable(['镜头','原片可比较鞋次','上一版外缘','本次外缘','有原片鞋边但模型不可见','钢刃'],[[s,v['joint']['n'],pair(v['previous']),pair(v['joint']),v['missing_with_source'],pair(v['steel'])] for s,v in sections.items()])
    body+='<h2>连续原片预测</h2><p>预留段在本轮调参前确定。遮住整段人体与鞋刀和两侧各 0.10 秒，重建覆盖它们的历史全身姿态控制点。相机、体形、手指模型与片段外的既有重建沿用同一节目；这些镜头在历史项目中已经看过。恢复原片后的数值属于拟合。以下各段逐曝光评分。</p>'+htmltable(['原片秒','镜头','曝光','遮挡时踝','恢复观测踝','遮挡时鞋边','恢复观测鞋边'],[[f"{r['start']:.2f}–{r['end']:.2f}",r['shot'],r['n'],pair(r['predicted_ankles']),pair(r['full_ankles']),pair(r['predicted_shoes']),pair(r['full_shoes'])] for r in heldwindows])
    body+='<h2>动作与支撑</h2><p>三维采用既有冰场尺度、固定体形和分段质量近似。下表只取四跳的空中内段。重力与角动量都参与求解，回算只检验相容性。角动量变化为向量相对均方根。</p>'+htmltable(['动作','原片内段','垂直加速度 m/s²','水平直线残差 mm','相对角动量变化'],[[j,f'{a:.2f}–{b:.2f}',full['flight'][j]['g'],full['flight'][j]['horizontal_rmse_mm'],full['flight'][j]['angular_relative_rms']] for j,a,b in JUMPS])
    body+='<h2>保留上身和膝时的双脚遮挡</h2><p>同一批预留原片，恢复头、肩臂、髋和膝的观测，双踝、鞋身、鞋口、钢刃以及支撑标签在整段和保护区仍被遮住。这个后续实验沿用冻结的损失函数；另用线搜索复核局部收敛。</p>'+htmltable(['条件','踝误差 px','鞋外缘误差 px','钢刃误差 px'],[[label,pair(v['ankles']),pair(v['shoe']),pair(v['steel'])] for label,v in zip(['全身遮挡','上身、髋、膝可见','相同目标继续收敛'],metrics['masked_feet'].values())])
    body+='<h2>片尾重播核对</h2><p>冻结后从片尾重播独立提取姿态，用上肢对齐时间，再比较运动员区域灰度。镜头几何与原转播吻合。3Lz 的慢放重复源曝光，不能增加接触时间分辨率。</p>'+htmltable(['节目段','重播 s','正片对应 s','灰度绝对差中位数 / 255','重复曝光分配'],[[s,str(v['replay_s']),str(v['native_matched_s']),num(v['median_mae_8bit']),v['duplicated_native_assignments']] for s,v in replay.items()])
    body+='<p>同机位重播使用另一套人体检测器读点，冻结后首次比较。下表按不重复的源曝光统计。检测器对快速转身与遮挡也会误认，属于独立读数而非三维真值。</p>'+htmltable(['节目段','曝光','上一版上肢','本次上肢','上一版踝','本次踝'],[[s,v['exposures'],pair(v['upper']['previous']),pair(v['upper']['joint']),pair(v['ankles']['previous']),pair(v['ankles']['joint'])] for s,v in secondary.items()])
    conditional_jumps=read(WORK/'conditional_jumps.json')['jumps']
    def extent(rows,key):
        v=[x[key] for x in rows if key in x]
        return f'{min(a for a,b in v):.3f}–{max(b for a,b in v):.3f}' if v else '无法界定'
    body+='<h2>各跳的条件估计</h2><p>取包含腾空中段的连续无支撑区间。起落各保留相邻真实曝光之间的整段。仅在两端标作支撑的钢刃均落在已复核支撑段实测残差尺度内时列数；尺度取该版本支撑高度误差的第 95 百分位。模型范围未包含机位尺度、体段质量和其他可行支撑史的误差，不能解释成置信区间。</p>'+htmltable(['动作','起跳原片秒','落冰原片秒','滞空 s','COM 高差 cm','COM 水平位移 m'],[[j,*[extent([r for r in rows if r.get('meets_stance_residual_scale')],k) for k in ['start','end','flight_s','height_cm','distance_m']]] for j,rows in conditional_jumps.items()])
    body+='<p>已复核支撑段，刀面距冰绝对值 '+pair(full['stance_height_cm'])+' cm，横向速度 '+pair(full['stance_lateral_mps'])+' m/s。抓刀段掌心到鞋后部 '+pair(full['grasp_cm'])+' cm。</p>'
    body+='<p>遮挡时也按 400 Hz 查询同一条曲线。鞋中心偏离前后两帧中点的距离为 '+pair(robust['obscured_boot_mid_to_chord_cm'])+' cm，最高 '+num(robust['obscured_boot_mid_to_chord_cm']['maximum'])+' cm。刀刃低于冰面的深度为 '+pair(robust['obscured_lowest_steel_penetration_cm'])+' cm。帧间最大鞋速 '+num(robust['obscured_peak_boot_speed_mps']['maximum'])+' m/s。</p>'
    body+='<p>支撑争议处保留四态权重，并分别求解两条条件运动轨迹。下表保留可区分的状态安排。刀高差表示条件敏感度，权重未校准为统计置信度。</p>'+htmltable(['原片秒','曝光','两解最大刀高差 cm','质心最大差 cm','两解人体回投中位 px'],[[f"{r['first_s']:.2f}–{r['last_s']:.2f}",r['n'],r['peak_clearance_difference_cm'],r['model_com_difference_cm'],' / '.join(num(v) for v in r['raw_body_reprojection_median_px'])] for r in choices['intervals']])
    (WORK/'review.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>全节目联合复核</title><style>body{font:16px/1.65 "Microsoft YaHei",sans-serif;max-width:1100px;margin:36px auto;padding:0 20px;color:#172b30}table{border-collapse:collapse;margin-bottom:28px}th,td{padding:5px 12px;border:1px solid #ccd8d9;text-align:right}th{background:#edf4f4}a{color:#11626f}h2{margin-top:30px}</style>'+body+'</html>','utf8')
    target=checked_path(PUBLIC/'joint_motion_1121.json')
    rec=dict(id='joint_motion_1121',status='全节目联合解及连续原片检验；单目支撑和精确起落时刻待定',accuracy_accepted=False,user_accepted=False,
        exposure_count=len(pts),source_seconds=[float(t[0]),float(t[-1])],native_source=read(PUBLIC/'jump_contact_1120.json')['native_source'],
        baseline=link(PUBLIC/'whole_motion_review_1121.json'),parameters=link(PUBLIC/'joint_motion_1121_body.npz'),
        blade_function=link(PUBLIC/'joint_motion_1121.npz'),native_fit=link(FINAL/'candidate.npz'),scene=link(FINAL/'viewer3d.json'),
        protocol=link(WORK/'protocol.json'),freeze=link(WORK/'freeze.json'),native_observation_review=link(WORK/'review_metrics.json'),
        physics=link(WORK/'subframes.json'),hypothesis_metrics=link(WORK/'support_branches.json'),hypothesis_curves=choices['conditional_solutions'],
        contact_and_identity=link(FINAL/'modes.npz'),review=str(WORK/'review.html'),review_video=video,query=str(FINAL/'QUERY_BLADES.cmd'),
        stages=['joint_evidence.py','joint_programme.py --initial','joint_arcs.py','joint_programme.py','joint_validation.py','joint_hypotheses.py'],
        development=link(WORK/'blind_development.json'),cold=link(WORK/'blind_held.json'),reconstruction=link(WORK/'delivery_whole.json'),
        proximal_visible=link(WORK/'body_visible_held.json'),proximal_convergence=link(WORK/'body_visible_converged_held.json'),
        replay=link(WORK/'replay_check.json'),conditional_jumps=link(WORK/'conditional_jumps.json'),reproduction=str(TOOLS/'joint_workflow.py'),
        named_features=link(WORK/'named_material_check.json'),outlier_list=link(WORK/'ankle_disagreements.json'),
        limits=['单场单机位、既有机位和人体标定、体段质量近似','冷检验移除本次人体鞋刀观测与旧姿态控制点；画面历史已见','精确首次接触、地面反力与单目深度没有独立真值'])
    write(target,rec)
if __name__=='__main__':register()
