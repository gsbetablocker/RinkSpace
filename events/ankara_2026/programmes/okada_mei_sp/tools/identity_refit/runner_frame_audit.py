"""Assemble every exposure, each foot, every action and all alternative contact histories on original PTS."""
import csv,sys,json,html,warnings
import numpy as np
from runner_image_review import ROOT,WORK,OBS,PROJECT,PROGRAM,read_json,write,digest,LABELS
from joint_validation import stat
from joint_delivery import PUBLIC,checked_path
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory

STATE=['腾空','左脚支撑','右脚支撑','双脚支撑']
def finite(x):
    return round(float(x),3) if np.isfinite(x) else None
def run(name):
    p=WORK/name;key=digest(p/'candidate.npz');m=np.load(p/'modes.npz');pts=m['pts'];t=pts/12800;n=len(t)
    with np.load(WORK/(name+'_whole.npz')) as source:z=dict(source)
    body_com=z['com']
    with np.load(WORK/('whole_rasters_'+name+'.npz')) as source:r=dict(source)
    v=read_json(WORK/('whole_video_'+name+'.json'))
    assert v['candidate']==key and v['exposures']==n and np.array_equal(pts,z['pts']) and np.array_equal(pts,r['pts'])
    with np.load(OBS/'shoe_occlusion_source.npz') as sh:
        shots=sh['shot_ids'];over=sh['source_pair_overlap'];visible=sh['visible']&(sh['role']==1)
        polygon=np.where(sh['boundary_valid'][...,None],sh['region'],np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            span=np.nanmax(np.nanmax(polygon,axis=2)-np.nanmin(polygon,axis=2),axis=-1)
    if 'new_boot90' in r:
        with np.load(ROOT/'original_boot_envelopes.npz') as sh:
            new_visible=sh['weight'].max(2)>0
            span=np.where(np.isfinite(span),span,sh['span'])
            visible=visible|new_visible
    raw=np.load(ROOT/'raw_lines.npz');mount=np.load(ROOT/'wide_fit.npz')
    assert np.array_equal(pts,mount['pts']) and np.array_equal(pts,raw['pts'])
    reasons=raw['reason'];assembled=mount['use'];dec=m['decision'];stage=m['source_fixed'];one=m['inferred_one'];amb=m['uncertain_source']
    alt=[np.load(WORK/(name+'_alt'+str(b))/'modes.npz')['decision'] for b in [1,2]]
    timeline=read_json(PROJECT/'events/ankara_2026/programmes/okada_mei_sp/action_timeline_1119.json')
    phases=timeline['phases'];act=np.full(n,-1,int)
    for j,phase in enumerate(phases):act[(pts>=phase['first_pts'])&(pts<phase['stop_pts_exclusive'])]=j
    assert (act>=0).all();foot_mask=np.array([[0,0],[1,0],[0,1],[1,1]],bool)[dec]
    pitch=z['clear_cm'];side=z['transverse_mps'];ank=z['source_associated_ankles'];body=z['joint_error']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);upper=np.nanmedian(body[:,5:11],axis=1)
    fn=BladeTrajectory(p/'trajectory.npz');trace=np.empty((n,2,3));hmin=np.full((n,2),np.nan);hmax=hmin.copy()
    for a in range(0,n,96):
        b=min(n,a+96);ix=np.arange(a,b)
        grid=np.minimum(t[ix,None]+np.arange(9)[None,:]/400,t[-1])
        pred=fn(grid.reshape(-1))['lowest_steel_m'].reshape(len(ix),9,2,3)
        trace[ix]=pred[:,0];same=shots[ix]==shots[np.minimum(n-1,ix+1)]
        hmin[ix[same]]=pred[same,:,:,2].min(1)*100;hmax[ix[same]]=pred[same,:,:,2].max(1)*100
    np.testing.assert_allclose(trace[:,:,2]*100,pitch,atol=1e-6)
    records=[];flags=np.empty((n,2),int);reasons_list=['可见钢刃单独读线','鞋底、刀架和钢刃共同定位','可见鞋体与刚性安装推断','双脚重叠，按鞋体与前后动作推断','足部源定位不足，按连续人体运动推断','由有来回光流核对的同一钢段定位']
    tracked=np.zeros((n,2),bool)
    if name in ('rigid_edges','reviewed_skates','visible_motion','optical_skates','contact_skates','seated_skates','mounted_final','programme_motion','reviewed_motion','skater_motion'):
        with np.load(ROOT/'paired_native_edges.npz') as z:tracked[z['ix'],z['foot']]=True
        reasons_list[5]='原片刀段与鞋刀结构互证，或有相邻曝光的直接钢材读线'
    elif (ROOT/'dense_material_flow.npz').exists():
        with np.load(ROOT/'dense_material_flow.npz') as z:tracked[z['ix'],z['foot']]=True
    independent={}
    confirm_tag=next(k for k in ['witness','sealed','confirm'] if (ROOT/(name+'_'+k+'_readings.json')).exists())
    confirmations=read_json(ROOT/(name+'_'+confirm_tag+'_readings.json'))
    readings=read_json(ROOT/(name+'_fresh_readings.json'))['rows']+read_json(ROOT/(name+'_confirm_readings.json'))['rows']
    if confirm_tag in ('witness','sealed'):readings+=read_json(ROOT/(name+'_sealed_readings.json'))['rows']
    if confirm_tag=='witness':readings+=confirmations['rows']
    for row in readings:
        if row['kind']=='steel':
            raw_values=row['current'].get('outer_normal_px',row['current']['nearest_px'])
            independent[(row['pts'],row['foot'])]=max((abs(v) if v is not None else np.inf for v in raw_values),default=np.inf)
    for row in read_json(ROOT/(name+'_source_mesh.json'))['rows']:
        errors=row['new']['outside_normal_px']
        independent[(row['pts'],row['foot'])]=max([abs(x) if x is not None else np.inf for x in errors])
    base=['源秒','源PTS','镜头','动作','主支撑判断','条件解释甲','条件解释乙','支撑依据','上肢关节中位_px','全人含鞋轮廓IoU']
    base+=['左髋残差_px','右髋残差_px','左膝残差_px','右膝残差_px','可比人体关节数','最大残差关节','该关节残差_px','模型COM X_m','模型COM Y_m','模型COM Z_m']
    joints=['鼻','左眼','右眼','左耳','右耳','左肩','右肩','左肘','右肘','左腕','右腕','左髋','右髋','左膝','右膝','左踝','右踝']
    cols=['回投判断','钢刃定位依据','原片材料搜索结果','鞋轮廓P90_px','可见钢材参考P90_px','材料模板P90_px','踝残差_px','最低钢点X_m','最低钢点Y_m','最低钢点Z_cm','下个曝光区间最低_cm','下个曝光区间最高_cm','最低钢点横向材料速度_mps','鞋轮廓投影缺失点数','钢刃投影缺失点数']
    if 'new_boot90' in r:cols+=['重新分割原片鞋体P90_px','重新分割鞋体回投缺失点数']
    side_audit=(ROOT/(name+'_edit_proof.json')).is_file()
    if side_audit:
        with np.load(ROOT/'programme_motion_source_sides.npz') as sh:
            np.testing.assert_array_equal(pts,sh['pts'])
            assigned,role=sh['assigned'],sh['role']
        side_read={(round(v['t']*12800),v['source_prompt']):v['current_px'] for v in read_json(ROOT/(name+'_edit_proof.json'))['rows']}
        role_name={'given physical side':'沿用原圈选侧','physical side inferred from distinct opposite ankle':'根据两踝和鞋位改判对侧','duplicate source choice':'两次圈中同一只鞋','ambiguous partial or overlapping source':'鞋体重叠或局部边界有歧义','no source mask':'无源鞋轮廓'}
        cols+=['原圈选归属复核','此圈选对应的身体侧','按复核侧重新计算鞋廓P90_px']
    for i in range(n):
        basis='动作复核指定支撑脚' if stage[i].any() else '已确认开场双支撑' if t[i]<=23.96 else '可确定有脚支撑，左右由运动推断' if one[i] else '支撑边界或左右有条件解释' if amb[i] or dec[i]!=alt[0][i] or dec[i]!=alt[1][i] else '全身、鞋刀与动作时序共同判定'
        row=[t[i],int(pts[i]),str(shots[i]),phases[act[i]]['action'],STATE[dec[i]],STATE[alt[0][i]],STATE[alt[1][i]],basis,finite(upper[i]),finite(r['full_iou'][i])]
        nb=int(np.isfinite(body[i]).sum());worst=int(np.nanargmax(body[i])) if nb else 0
        row.extend([*[finite(v) for v in body[i,11:15]],nb,joints[worst] if nb else '',finite(body[i,worst]),*[finite(v) for v in body_com[i]]])
        for f in range(2):
            foot_start=len(row)
            flag=0 if (int(pts[i]),f) in independent else 5 if tracked[i,f] else 1 if assembled[i,f] else 3 if over[i]>.12 else 2 if visible[i,f] else 4
            flags[i,f]=flag
            threshold=max(3.,.2*span[i,f]) if np.isfinite(span[i,f]) else 3.
            reading=independent.get((int(pts[i]),f))
            if reading is not None:grade='钢刃读线未覆盖或可见偏差超过3像素' if reading>3 else '钢刃已读部分误差在3像素内'
            elif r['missing_steel_points'][i,f]>0:grade='原片有钢材参考，模型该脚钢刃无可见投影'
            elif r['missing_shoe_points'][i,f]>0 or r['arc90'][i,f]>threshold:grade='源鞋轮廓与模型明显冲突'
            elif np.isfinite(r['steel90'][i,f]):grade='有钢刃图像参考，局部误差超过3像素' if r['steel90'][i,f]>3 else '已取钢材参考点P90在3像素内'
            elif flag==1:grade='刀架及鞋底结构匹配，钢刃身份由安装关系约束'
            elif flag==5:grade='有随时间跟踪的钢段，需与原片外缘核对'
            else:grade='鞋体可核，钢刃按安装关系推断' if visible[i,f] else '钢刃按相邻动作与刚性鞋刀推断'
            row.extend([grade,reasons_list[flag],LABELS[reasons[i,f]],*[finite(x) for x in [r['arc90'][i,f],r['steel90'][i,f],r['mount90'][i,f],ank[i,f],*trace[i,f,:2],pitch[i,f],hmin[i,f],hmax[i,f],side[i,f],r['missing_shoe_points'][i,f],r['missing_steel_points'][i,f]]]])
            if 'new_boot90' in r:
                row.extend([finite(r['new_boot90'][i,f]),finite(r['new_boot_missing_points'][i,f])])
                if (r['new_boot90'][i,f]>max(5.,threshold) or r['new_boot_missing_points'][i,f]>0):
                    row[foot_start]+='；重新分割的可见鞋轮廓与回投冲突'
            if side_audit:
                physical=int(assigned[i,f])
                raw_p90=r['new_boot90'][i,f] if physical==f else np.nan
                value=side_read.get((int(pts[i]),f),raw_p90)
                row.extend([role_name[str(role[i,f])],['左','右'][physical] if physical>=0 else '',finite(value) if value is not None else None])
        records.append(row)
    headers=base+[s+'脚'+c for s in ['左','右'] for c in cols]
    csvpath=ROOT/'逐曝光复核.csv'
    with csvpath.open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.writer(handle);writer.writerow(headers);writer.writerows(records)
    def group(ix):
        return dict(n=int(ix.sum()),upper_joint_px=stat(upper[ix]),full_body_iou=stat(r['full_iou'][ix]),
            shoe90_px=[stat(r['arc90'][ix,f]) for f in range(2)],steel90_px=[stat(r['steel90'][ix,f]) for f in range(2)],
            steel_missing_points=int(np.nansum(r['missing_steel_points'][ix])),shoe_missing_points=int(np.nansum(r['missing_shoe_points'][ix])),
            interpreted_stance_gap_cm=stat(abs(pitch[foot_mask&ix[:,None]])),reviewed_stance_gap_cm=stat(abs(pitch[stage&ix[:,None]])),
            transverse_mps=stat(side[stage&ix[:,None]]),below_ice_cm=stat(np.maximum(0,-hmin[ix])),conditional_disagreements=int(((dec!=alt[0])|(dec!=alt[1]))[ix].sum()))
    summary=dict(candidate_sha256=key,source_sha256=read_json(ROOT/'image_method.json')['source_sha256'],counts=[n,n*2],overall=group(np.ones(n,bool)),
        by_shot={str(s):group(shots==s) for s in np.unique(shots)},phases=[dict(id=phase['id'],action=phase['action'],start=phase['first_seconds'],
        end=phase['last_seconds'],**group(act==j)) for j,phase in enumerate(phases)],source_identification=dict(zip(reasons_list,np.bincount(flags.ravel(),minlength=5).tolist())),
        contact=read_json(p/'continuous_contact.json'),flight=read_json(WORK/(name+'_whole.json'))['flight'],fresh=read_json(ROOT/(name+'_fresh_readings.json'))['summary'],
        interpolation_experiment=read_json(ROOT/'skating_cold_fresh.json')['total'],confirmation=confirmations['summary'],
        alternative_branches=[read_json(WORK/(name+'_alt'+str(x))/'continuous_contact.json') for x in (1,2)],conditional_jumps=read_json(ROOT/(name+'_jumps.json'))['jumps'])
    from collections import Counter
    summary['foot_readout_counts']=dict(Counter(row[k] for row in records for k in [len(base),len(base)+len(cols)]))
    summary['visual_flags']='逐曝光筛查。明显鞋轮廓冲突为源鞋边无同侧可见回投，或 P90 大于 3 像素且超过该源鞋轮廓跨度的五分之一。3 像素仅用于浏览筛查，不代表全部物理误差。'
    if (ROOT/'covered_steel_fresh.json').exists():summary['steel_withheld_visible_body']=read_json(ROOT/'covered_steel_fresh.json')['total']
    if (ROOT/'boot_checked_fresh.json').exists():summary['steel_withheld_visible_body_and_boot']=read_json(ROOT/'boot_checked_fresh.json')['total']
    if 'new_boot90' in r:
        summary['original_boot_envelope_error']=[stat(r['new_boot90'][:,f]) for f in range(2)]
    if (ROOT/(name+'_unseen_cold_fresh.json')).exists():
        summary['unseen_continuous']=dict(protocol=read_json(ROOT/'unseen_body_protocol.json'),
            exterior_prediction=read_json(ROOT/(name+'_unseen_cold_fresh.json')),
            photograph_available=read_json(ROOT/(name+'_unseen_visible.json')))
    summary['confirmation_role']=confirmations['role']
    summary['withholding_scope']='九段连续人工读线未作拟合目标，先前候选的汇总结果已查看。图像拟合可读取原片。另在十段连续盲测中去除内段及缓冲区的原片观测，并从外部重建全部人体控制点。沿用同一相机、体形及全节目安装参数。'
    summary['source_render_verification']=read_json(ROOT/'render_hash_verification.json')
    summary['occlusion_regression']=read_json(ROOT/'depth_regression.json')
    summary['physics_and_joint_bounds']=read_json(ROOT/(name+'_physics.json'))
    if (ROOT/(name+'_event_images.json')).exists():summary['event_image_comparisons']=str(ROOT/(name+'_event_images.json'))
    if (ROOT/(name+'_cold_fresh.json')).exists():
        summary['interpolation_experiment']=read_json(ROOT/(name+'_cold_fresh.json'))['total']
        summary['interpolation_protocol']=read_json(ROOT/(name+'_reserved_protocol.json'))
    if (ROOT/(name+'_boot_comparison.json')).exists():summary['same_original_boot_comparison']=read_json(ROOT/(name+'_boot_comparison.json'))
    if side_audit:
        summary['source_side_check']=read_json(ROOT/'programme_motion_source_sides.json')
        summary['edit_regions']=read_json(ROOT/(name+'_edit_proof.json'))['edit_regions']
    for field,suffix in [('skating_dynamics','_glide.json'),('continuous_ice_and_flight','_leg_check.json')]:
        if (ROOT/(name+suffix)).is_file():summary[field]=read_json(ROOT/(name+suffix))
    if 'unseen_continuous' in summary:summary['withholding_scope']+='另有冻结参数后封存的八段，232 次内段曝光，连同两侧缓冲共 312 次曝光；去除整个人体和足鞋的内段观测。'
    write(ROOT/'programme_audit.json',summary)
    videos=[(a,b,k,path) for k,(a,b,path) in v['clips'].items()]+[(159.48,161.10,'旋转支撑',str(p/'support_spin_reprojection.mp4')),(66.96,67.4,'滑行',str(p/'glide_reprojection.mp4'))]
    links=' '.join(f'<a href="../{name}/{html.escape(__import__("pathlib").Path(path).name)}">{k} · {a:.2f}–{b:.2f} 秒</a>' for a,b,k,path in videos)
    sheet=ROOT/'index.html'
    pagedata=json.dumps(records,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    heading=json.dumps(headers,ensure_ascii=False)
    panel='''<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>冈田芽衣 · 全节目鞋刀复核</title>
<style>body{font:16px/1.6 "Microsoft YaHei",sans-serif;max-width:1060px;margin:2em auto;padding:0 1em;color:#172b35;background:#f5f7f8}h1,h2{line-height:1.25}a{color:#05647a;margin-right:12px}input,button{font:inherit;padding:.25em}table{border-collapse:collapse;width:100%;background:white}th,td{border-bottom:1px solid #d4dde0;text-align:left;padding:.28em .6em}img{max-width:100%}</style>
<h1>冈田芽衣短节目 · 逐曝光复核</h1><p>原片 22.120–188.680 秒，9 个镜头，共 8,329 次曝光。逐脚列出能看见的材料、模型在冰面上的位置及支撑解释。误差用原片像素，冰上位置用场地坐标。空项表示该曝光缺少相应可比观测。</p>
<p><a href="逐曝光复核.csv">完整逐曝光表</a><a href="programme_audit.json">159 个动作分段与分镜统计</a><a href="NAME_fresh_cards.jpg">连续原片上的新读线</a><a href="NAME_source_mesh.jpg">用户指出的钢刃与前版对照</a></p>
<p><a href="../NAME/whole_programme_reprojection.mp4">全节目原片 / 三维回投</a> LINKS</p>
<h2>按原片时间查看</h2><p><label>原片秒数 <input id="sec" type="number" step=".02" min="22.12" max="188.68" value="48.78"></label> <button id="prev">上一曝光</button> <button id="next">下一曝光</button></p><div id="data"></div>
<p>连续回投影片每秒 50 次曝光。鞋轮廓 P90 为当帧可见鞋边点到同侧模型边界的第 90 百分位距离。材料模板受姿态和图像共同影响。无观测处的钢刃由鞋底安装关系、人体姿态、支撑解释及前后运动决定。各条件解均可查询；统计不足以给出经校准的触冰概率。</p><script>'''
    js="""let rows=DATASET,fields=HEADERS,ix=0;let sec=document.getElementById('sec');function show(i){ix=Math.max(0,Math.min(rows.length-1,i));let r=rows[ix];sec.value=r[0].toFixed(3);let t='<table>';for(let k=0;k<10;k++)t+='<tr><th>'+fields[k]+'</th><td>'+String(r[k]??'—')+'</td></tr>';t+='</table><table><tr><th>逐脚读数</th><th>左脚</th><th>右脚</th></tr>';let w=(fields.length-10)/2;for(let j=0;j<w;j++)t+='<tr><th>'+fields[10+j].slice(2)+'</th><td>'+String(r[10+j]??'—')+'</td><td>'+String(r[10+w+j]??'—')+'</td></tr>';document.getElementById('data').innerHTML=t+'</table>'}sec.onchange=()=>show(Math.round((Number(sec.value)-22.12)*50));document.getElementById('prev').onclick=()=>show(ix-1);document.getElementById('next').onclick=()=>show(ix+1);show(Math.round((48.78-22.12)*50));</script></html>"""
    js=js.replace('k<10','k<'+str(len(base))).replace('fields.length-10','fields.length-'+str(len(base))).replace('[10+','['+str(len(base))+'+')
    panel=panel.replace('NAME_fresh_cards.jpg','NAME_'+confirm_tag+'_cards.jpg')
    modal_path=ROOT/(name+'_branch_videos.json')
    if modal_path.is_file():
        modal=read_json(modal_path)
        clip_links=' '.join(f'<a href="../{name}/{__import__("pathlib").Path(info["path"]).name}">{jump} · {info["first"]:.3f}–{info["last"]:.3f} 秒</a>' for jump,info in modal['clips'].items())
        panel=panel.replace('<h2>按原片时间查看</h2>','<h2>同一曝光下的三种支撑解释</h2><p>用 PotPlayer 打开。每列展示同一次曝光的全身及足部。原片、主解、条件甲和条件乙从左到右排列。</p><p>'+clip_links+'</p><h2>按原片时间查看</h2>')
    jump_rows=[]
    for jump,branches in summary['conditional_jumps'].items():
        for branch in branches:
            if 'range' not in branch:continue
            t_range=lambda pair:'–'.join(f'{x:.3f}' for x in pair)
            def value(k,scale):
                lo,hi=branch['range'][k]
                return f"{branch['midpoint'][k]*scale:.2f}（{lo*scale:.2f}–{hi*scale:.2f}）"
            flight=branch['ballistic_extrapolation']
            est=flight.get('extrapolated_midpoint')
            check=('%0.1f cm / %0.2f m'%(est[0]*100,est[1])) if est is not None else ''
            gap=max(branch['contact_gap_cm'])*10
            cells=[jump,['主解','条件甲','条件乙'][branch['branch']],t_range(branch['take']),t_range(branch['land']),value(0,100),value(1,1),value(2,1),check,('%.1f mm'%gap)]
            jump_rows.append('<tr>'+''.join('<td>'+c+'</td>' for c in cells)+'</tr>')
    jump_panel='<h2>四次腾空的条件测量</h2><p>时间为原片秒数。高度从起跳瞬间的质心算到最高点，远度取两次接触之间质心的水平位移模长。每格先给起落区间中点的结果，括号枚举相邻两次曝光之间的端点变化。相机、身高、体段质量与安装参数固定；这些是模型条件范围，统计置信度未经标定。倒数第二列将空中段的质心速度外推到同一对起落时刻，供核对高度和远度对端点的敏感性。最后一列为条件解已指定接触的两次曝光中较大的刀冰间距绝对值。</p><table><tr>'+''.join('<th>'+k+'</th>' for k in ['跳跃','支撑解释','起跳窗口 s','落冰窗口 s','高度 cm','远度 m','滞空 s','空中段外推高度 / 远度','接触曝光刀冰差'])+'</tr>'+''.join(jump_rows)+'</table>'
    if 'unseen_continuous' in summary and 'skating_dynamics' in summary:
        held=summary['unseen_continuous']
        optical=held['photograph_available']['total']['new_boot90']
        exterior=held['exterior_prediction']['total']['new_boot90']
        spin=summary['physics_and_joint_bounds']['spin_at_160_68_cm']
        slip=summary['skating_dynamics']
        pair=lambda v:' / '.join(f"{q['median']:.1f}" for q in v)
        residual='；'.join(f"{label} {summary['physics_and_joint_bounds']['joint_domain'][key]['outside']} 帧" for label,key in [('左膝','left_knee'),('右膝','right_knee')])
        check_panel=(f"<h2>哪些结论经得起原片核对</h2><p>八段封存检验共 {held['protocol']['core_exposures']} 次曝光。保留原片时，逐曝光鞋边 P90 的中位数为左 / 右 {pair(optical)} 像素；遮去整段人体和鞋的观测、只给段外姿态后为 {pair(exterior)} 像素。遮挡钢刃的位置只能按鞋体刚性安装和相邻动作估计。</p>"
            f"<p>160.680 秒旋转支撑，左刀最低点距冰面从 {spin[0]:.2f} cm 降至 {spin[-1]:.2f} cm。在有连续支撑判定、可测刀向且纳入滑行优化的样本中，同一钢材点横向速度 P95 从 {slip['transverse_before_mps'][1]:.2f} 降至 {slip['transverse_after_mps'][1]:.2f} m/s。人体关节仍有超出登记活动范围的曝光，{residual}。整段三维运动精度尚未通过验收。</p>")
        panel=panel.replace('<h2>按原片时间查看</h2>',check_panel+'<h2>按原片时间查看</h2>')
    evidence_links=''.join(f'<a href="{name}{ext}">{title}</a>' for title,ext in [('3F 原片逐曝光对照','_3F.jpg'),('人体、鞋、刀同帧','_evidence.jpg'),('切镜两侧与左右脚复核','_edits.jpg'),('各镜头最大鞋廓偏差','_worst.jpg')] if (ROOT/(name+ext)).is_file())
    panel=panel.replace('<h2>按原片时间查看</h2>','<p>'+evidence_links+'</p><h2>按原片时间查看</h2>')
    panel=panel.replace('<h2>按原片时间查看</h2>',jump_panel+'<h2>按原片时间查看</h2>')
    sheet.write_text(panel.replace('NAME',name).replace('LINKS',links)+js.replace('DATASET',pagedata).replace('HEADERS',heading),encoding='utf8')
    record=dict(candidate=key,source=v['source_first_s'],last=v['source_last_s'],exposures=n,original_sha256=summary['source_sha256'],viewer=str(p/'viewer3d.json'),video=v,report=str(sheet),frame_table=str(csvpath),direct_validation=str(ROOT/(name+'_fresh_readings.json')),phase_report=str(ROOT/'programme_audit.json'),function='mounted_skates_1121.npz',body='mounted_skates_1121_body.npz',held_predictions=str(ROOT/('skating_cold_fresh.json' if name=='skating_delivery' else 'mounted_cold_fresh.json')),branches=[str(WORK/(name+'_alt'+str(i))/'trajectory.npz') for i in (1,2)])
    record.update(direct_validation=str(ROOT/(name+'_'+confirm_tag+'_readings.json')),hidden_blade_with_boot=str(ROOT/'boot_checked_fresh.json'),held_predictions=str(ROOT/'skating_cold_fresh.json'),renderer_verification=str(ROOT/'render_hash_verification.json'),query=str(p/'QUERY_BLADES.cmd'),launcher=str(p/'START_REFITTED_3D.cmd'),conditional_measurements=str(ROOT/(name+'_jumps.json')),physics=str(ROOT/(name+'_physics.json')),interpretation=summary['withholding_scope'])
    if (ROOT/(name+'_cold_fresh.json')).exists():record['held_predictions']=str(ROOT/(name+'_cold_fresh.json'))
    method_files=['runner_visible_boot.py','runner_boot_cache.py','runner_shell_bounds.py','runner_paired_material.py','runner_ground_ik.py','runner_glide_constraint.py','runner_axial_fit.py','runner_rgb_collar.py','runner_view_angle.py','runner_source_selection.py','runner_material_offset.py','runner_leg_contact.py','runner_inertial_motion.py','runner_foot_identity_review.py','runner_boundaries.py','runner_support_inertia.py']
    folder=__import__('pathlib').Path(__file__).parent
    record['source_method_hashes']={k:digest(folder/k) for k in method_files}
    record['published_hashes']={k:digest(PUBLIC/k) for k in ('mounted_skates_1121.npz','mounted_skates_1121_body.npz')}
    if 'unseen_continuous' in summary:record['untouched_intervals']=str(ROOT/(name+'_unseen_cold_fresh.json'))
    record.update(source_foot_selection=str(__import__('pathlib').Path(read_json(ROOT/'visible_boot_masks/active.json')['folder'])/'provenance.json'),
        examples=str(ROOT/(name+'_evidence.jpg')),all_action_image_comparison=str(ROOT/(name+'_boot_comparison.json')),
        event_image_comparison=str(ROOT/(name+'_event_images.json')),reproduction='tools/identity_refit/joint_workflow.py mounted',
        input_scale_cm=153.,independent_3d_ground_truth=False,accuracy_accepted=False)
    if (ROOT/(name+'_leg_check.json')).exists():record['support_subframes']=str(ROOT/(name+'_leg_check.json'))
    if modal_path.is_file():record['branch_playback']=str(modal_path)
    if side_audit:record.update(foot_association=str(ROOT/'programme_motion_source_sides.json'),edit_review=str(ROOT/(name+'_edit_proof.json')))
    if (ROOT/(name+'_glide.json')).is_file():record['glide_motion']=str(ROOT/(name+'_glide.json'))
    write(checked_path(PUBLIC/'mounted_skates_1121.json'),record)
    print('audit',len(records),len(summary['phases']),sheet,flush=True)
if __name__=='__main__':run(sys.argv[1])
