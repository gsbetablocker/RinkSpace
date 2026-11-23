"""Publish the verified full material and motion model with its real source-clock comparisons."""
from pathlib import Path
import json,numpy as np
from joint_evidence import WORK,OBS,PREVIOUS,PROGRAM,digest,write
from joint_delivery import PUBLIC,TOOLS,checked_path
from joint_report import htmltable,read,link,status_subtitles
from joint_validation import stat
from joint_named_refit import LEDGER

def pair(s):
    return '—' if not s['n'] else f"{s['median']:.2f} / {s['p95']:.2f}"
def rng(rows,k,scale=3):
    v=[r[k] for r in rows if k in r]
    return (f'{min(z[0] for z in v):.{scale}f}–{max(z[1] for z in v):.{scale}f}' if v else '待定')

def run():
    base=WORK/'named_delivery';core=read(WORK/'delivery_whole.json');full=read(WORK/'named_delivery_whole.json');blind=read(WORK/'named_blind_held.json')
    partial=read(WORK/'named_body_visible_held.json');named=read(WORK/'named_material_comparison.json')['scores']
    video=read(WORK/'whole_video_named_delivery.json');freeze=read(WORK/'named_method.json');branch=read(WORK/'support_branches_named_delivery.json')
    jumps=read(WORK/'conditional_jumps_named_delivery.json');phys=read(WORK/'subframes_named_delivery.json')
    with np.load(WORK/'whole_rasters_named_delivery.npz') as z:ras=dict(z)
    with np.load(PROGRAM/'flip_feet_1121/all_exposures.npz') as z:old=z['shoe_arc_median_px'][1]
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        shots=z['shot_ids'];visible=z['visible']&(z['role']==1)&(z['boundary_valid'].sum(-1)>=8)
    with np.load(base/'modes.npz') as z:modes=dict(z)
    with np.load(WORK/'named_delivery_whole.npz') as z:v=dict(z)
    with np.load(WORK/'named_blind_held.npz') as z:h=dict(z)
    with np.load(WORK/'named_body_visible_held.npz') as z:p=dict(z)
    assert video['candidate']==full['candidate_sha256']==digest(base/'candidate.npz') and video['exposures']==len(shots)
    np.testing.assert_array_equal(ras['pts'],modes['pts']);status_subtitles(video,modes)
    sec=modes['pts']/12800;shared=np.isfinite(ras['arc'])&np.isfinite(old)
    def image_stat(on):
        ok=shared&on[:,None];return dict(previous=stat(old[ok]),full=stat(ras['arc'][ok]),steel=stat(ras['steel'][on]),
            old_over10=int((old[ok]>10).sum()),new_over10=int((ras['arc'][ok]>10).sum()),
            raw_visible_but_missing_projection=int((visible[on]&~np.isfinite(ras['arc'][on])).sum()),fg=stat(ras['iou'][on]))
    allm=image_stat(np.ones(len(sec),bool));parts={s:image_stat(shots==s) for s in np.unique(shots)}
    protected=h['selected'];restored=dict(ankle=stat(v['joint_error'][protected,15:]),shoe=stat(ras['arc'][protected]),steel=stat(ras['steel'][protected]))
    src=read(base/'source.json')['whole_programme_joint_motion'];data=dict(mesh=allm,by_shot=parts,counts=src['source_counts'],restored=restored,
        when_black=blind['visible_shoe_arc_px']['joint'],when_proximal=partial['visible_shoe_arc_px']['joint'])
    before=read(WORK/'review_metrics.json');samples=[]
    from render_review import Model
    from observe import traces
    model=Model(base)
    for t in [48.08,48.10,48.14,48.18,48.76,48.78,48.8,48.82]:
        i=np.abs(sec-t).argmin();record=dict(t=t,ankles_px=v['source_associated_ankles'][i].round(2).tolist(),steel_cm=v['clear_cm'][i].round(2).tolist(),
            visible_shoe_arc=[None if not np.isfinite(x) else round(float(x),2) for x in ras['arc'][i]])
        if t in traces:
            m=model.masks([i])[0];columns=[]
            for x,y in traces[t]:
                yy=np.flatnonzero(m[:,x]==5);columns.append(int(yy.max()-y) if len(yy) else None)
            record['right_steel_y_minus_image_px']=columns
        samples.append(record)
    data['3F']=samples;write(WORK/'latest_metrics.json',data)
    lines=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>冈田芽衣短节目 · 全节目联合复核</title><style>body{font:16px/1.65 "Microsoft YaHei",sans-serif;max-width:1120px;margin:32px auto;padding:0 20px;color:#172b30}table{border-collapse:collapse;margin:12px 0 28px}th,td{padding:5px 10px;border:1px solid #cbd7d9;text-align:right}th{background:#edf4f4}a{color:#145966}small{color:#444}</style>',
        '<h1>冈田芽衣短节目 · 全节目三维重建</h1><p>原片 00:22.120–03:08.680，9 个镜头，8,329 次曝光。人体、两只鞋的材料和动作关系共用同一套连续三维姿态。人体轮廓为绿色，左鞋橙色，右鞋蓝色，钢刃和刀齿玫红色。</p>',
        '<p><a href="named_delivery/whole_programme_reprojection.mp4">全节目原片与回投（PotPlayer）</a>　<a href="named_delivery/3F_reprojection.mp4">3F</a>　<a href="named_delivery/3T_reprojection.mp4">3T</a>　<a href="named_delivery/2A_reprojection.mp4">2A</a>　<a href="named_delivery/3Lz_reprojection.mp4">3Lz</a>　<a href="named_delivery/START_REFITTED_3D.cmd">本地三维</a>　<a href="named_delivery/QUERY_BLADES.cmd">查询任意原片时刻的双刀</a></p>',
        '<p><a href="named_delivery/3F_examples.png">3F 指定帧</a>　<a href="named_delivery/programme_nine.jpg">九镜头原片对照</a>　<a href="named_delivery/held_original_predictions.mp4">13 段连续原片：遮住后预测与恢复观测后的重建</a>。全片和各跳的同名可选字幕标注鞋边是否有原片观测、哪些曝光仍有多种支撑解释。</p>',
        '<h2>可见人体与鞋刀</h2><p>误差以 1920×1080 原片像素计，表内为中位数 / 第 95 百分位。鞋外缘和可见钢刃按全部曝光重新渲染。原片上能够辨认材料位置的读数有自身误差，人体检测点也有误标。</p>']
    rows=[[label,pair(full[k]['previous']),pair(core[k]['joint']),pair(full[k]['joint'])] for label,k in [('肩肘腕','upper'),('髋','hips'),('膝','knees'),('踝','ankles')]]
    rows.extend([['同脚可见鞋外缘',pair(allm['previous']),pair(before['all_mesh']['joint']),pair(allm['full'])],
        ['能固定左右脚的直接材料点（227）',pair(named['fixed_side_direct_material_points']['previous']),pair(named['fixed_side_direct_material_points']['joint']),pair(named['fixed_side_direct_material_points']['named'])],
        ['单独可辨的钢刃','—',pair(before['all_mesh']['steel']),pair(allm['steel'])]])
    lines.append(htmltable(['比较项','此前鞋刀轮廓版','加入具名材料前','本次全量模型'],rows))
    lines.append(f"<p>可用的 {allm['fg']['n']:,} 次曝光中，模型轮廓与原片人体前景的交并比中位数为 {allm['fg']['median']:.3f}（1 表示完全重合）。关节误差下降后，轮廓仍有可见偏差。</p>")
    lines.append('<p>具名观测含鞋口、鞋头、鞋跟、后跟块、鞋底和刀端。持续跟踪的同一只鞋共用脚号；允许左右两种归属的材料点保留轨迹级权重。鞋后端与前端仍有差别。</p>')
    lines.append(htmltable(['明确脚号的材料','数量','此前鞋刀版','本次'],[[k,v['named']['n'],pair(v['previous']),pair(v['named'])] for k,v in named['by_semantic'].items() if v['named']['n']]))
    lines.append('<h2>未参与本轮材料调参的观测</h2><p>最初冻结的 13 段覆盖九个镜头和四次腾空，整段连同两侧各 0.10 秒移除原片观测，并重新初始化受影响的旧姿态控制点。另做双踝和双鞋遮挡实验，恢复头、肩臂、髋、膝的观测。相机、体形、手指与片段外历史来自同一节目。首次全遮挡结果已在后续增加具名材料前打开，保留其记录。恢复全部原片的结果是重建误差。</p>')
    lines.append(htmltable(['同一批预留曝光','踝 px','可见鞋边 px','可见钢刃 px'],[[label,pair(q['ankles']['joint']),pair(q['visible_shoe_arc_px']['joint']),pair(q['visible_steel_px'])] for label,q in [('全身及双鞋遮住',blind),('上身、髋、膝可见，双踝和双鞋遮住',partial)]]+[['全部观测恢复',pair(restored['ankle']),pair(restored['shoe']),pair(restored['steel'])]]))
    lines.append('<p>增加具名材料之前，另按观测覆盖预留九段连续原片及保护区。该检验只遮住新增的具名材料及来自相应锚点的跟踪读数，原有轮廓和人体仍可用。能确定脚号的直接材料点很少，模糊脚号的距离只给出两脚中较近者的下界。</p>')
    lines.append(htmltable(['新增材料检验','数量','加入具名材料前','本次'],[[lbl,named[k]['named']['n'],pair(named[k]['joint']),pair(named[k]['named'])] for lbl,k in [('预留的直接材料点，脚号明确','withheld_fixed_side_direct_material_points'),('预留的直接材料点，脚号不定','withheld_ambiguous_side_direct_points_nearest_lower_bound'),('原有另行核对点','additional_readings')]]))
    by=[]
    for a,b in read(WORK/'protocol.json')['test_s']:
        ix=(sec>=a-1e-8)&(sec<=b+1e-8);by.append([f'{a:.2f}–{b:.2f}',str(shots[ix][0]),int(ix.sum()),pair(stat(h['shoe_arc'][ix])),pair(stat(p['shoe_arc'][ix])),pair(stat(ras['arc'][ix]))])
    lines.append(htmltable(['原片秒','镜头','曝光','全遮挡鞋边','双鞋遮挡鞋边','恢复观测鞋边'],by))
    lines.append('<h2>每个镜头</h2>'+htmltable(['镜头','可比较足次','此前鞋外缘','本次鞋外缘','可见钢刃','有原片轮廓却无模型投影'],[[s,v['full']['n'],pair(v['previous']),pair(v['full']),pair(v['steel']),v['raw_visible_but_missing_projection']] for s,v in parts.items()]))
    lines.append('<h2>动力学与支撑</h2><p>空中内段取原片 48.24–48.70、49.64–50.02、77.76–78.14、117.32–117.70 秒。分段质量估计包含两只鞋。重力和角动量参与求解，这里检验与自由飞行的相容性。</p>')
    lines.append(htmltable(['动作','垂直加速度 m/s²','水平直线 RMS mm','角动量向量相对 RMS'],[[j,q['g'],q['horizontal_rmse_mm'],q['angular_relative_rms']] for j,q in full['flight'].items()]))
    lines.append('<p>已复核支撑段，刀面距冰绝对值 '+pair(full['stance_height_cm'])+' cm，横向速度 '+pair(full['stance_lateral_mps'])+' m/s。抓刀段掌心到鞋后段 '+pair(full['grasp_cm'])+' cm。对两帧间遮挡或重叠的单脚区间，以 400 Hz 查询原生曲线，鞋中心在曝光中间偏离两端连线中点 '+pair(phys['obscured_boot_mid_to_chord_cm'])+' cm；低于冰面的深度 '+pair(phys['obscured_lowest_steel_penetration_cm'])+' cm，最大 '+f"{phys['obscured_lowest_steel_penetration_cm']['maximum']:.2f} cm。"+'</p>')
    lines.append('<p>四种状态为腾空、左支撑、右支撑和双支撑。对 '+str(len(branch['intervals']))+' 段争议分别求两条连续人体和刀轨。下表只列两端假定支撑的实际钢刃都在复核支撑段误差尺度（'+f"{jumps['empirical_contact_residual_reference_cm']:.2f}"+' cm）内的路径。范围包括相邻原始曝光间隔，未校准为统计置信区间。没有通过此检查的跳跃保留为待定。</p>')
    lines.append(htmltable(['动作','通过接触几何检查的路径 / 3','起跳原片 s','落冰原片 s','滞空 s','COM 高差 cm','COM 水平位移 m'],[[j,str(len(ok))+' / 3',*[rng(ok,k,2 if k=='height_cm' else 3) for k in ['start','end','flight_s','height_cm','distance_m']]] for j,rs in jumps['jumps'].items() for ok in [[r for r in rs if r.get('meets_stance_residual_scale')]]]))
    lines.append('<p><a href="conditional_jumps_named_delivery.json">全部条件跳跃读数及支撑钢刃残差</a>　<a href="support_branches_named_delivery.json">逐段支撑分歧和两条刀轨地址</a>　<a href="branch_feasibility_named_delivery.json">逐段支撑高度可行性</a>　<a href="latest_metrics.json">材料与逐镜头数据</a>　<a href="review.html">前一轮联合求解、盲检历史及原始观测冲突</a>。片尾重播与比赛画面同机位，3Lz 慢放重复曝光，不能增加新的视角或接触时刻分辨率。</p>')
    profiles=read(WORK/'ballistic_contact_profiles.json')
    check3f=profiles['jumps']['3F']
    example14=next(s for s in samples if s['t']==48.14)
    example78=next(s for s in samples if s['t']==48.78)
    line=example78['right_steel_y_minus_image_px']
    lines.append(f"<p>3F 原片 48.140 秒，主轨右刀最低点距冰 {example14['steel_cm'][1]:.2f} cm，使该帧的支撑标签失去几何依据。48.780 秒，在原片上沿右刀分别读出 {len(line)} 个位置，回投钢刃比原片高 0–{abs(min(line))} px；这组点参与过修订。</p>")
    lines.append('<h2>3F 在 48.196 秒起跳是否可行</h2><p>固定关节姿态，容许全身平移，要求两端最低钢点接冰，空中质心水平匀速、垂直加速度 −9.81 m/s²。3F 共检查 '+str(check3f['total'])+' 组起落时刻，其中 '+str(check3f['geometrically_feasible'])+' 组在 400 Hz 采样下的空中穿冰不超过 0.5 mm。下表用同一组空中曝光比较相对主轨的回投移动量，并用各自起落内侧 60 ms 的原片人体点和可见钢刃点复核。不同边界包含的观测数会变化。</p>')
    checks=[('空中最接近主轨',check3f['best']),('指定起跳',check3f['at_user_suggested_takeoff']),('指定起跳，落冰不晚于 48.800',check3f['suggested_takeoff_landing_by_4880'])]
    lines.append(htmltable(['条件','起跳 s','落冰 s','空中相对主轨 RMS px','边界人体中位 px','边界钢刃点数','边界钢刃中位 px'],[[label,r['takeoff_s'],r['landing_s'],round(r['native_core_rms_translation_px'],2),r['boundary_body_residual_px']['median'],r['boundary_material_point_to_runner_px']['n'],r['boundary_material_point_to_runner_px']['median']] for label,r in checks if r]))
    lines.append('<p>这里检验的是给定姿态下时刻与原片能否相容。三位小数表示输入的时刻假设，给实际起落定时仍缺少独立的接触观测。<a href="ballistic_contact_profiles.json">四跳的全部接触条件与残差</a>　<a href="named_delivery/support_alternatives.mp4">争议支撑的两条三维解与主轨、原片并排（PotPlayer）</a></p>')
    (WORK/'latest.html').write_text(''.join(lines)+'</html>','utf8')
    metadata=dict(id='joint_named_1121',status='全节目人体、两鞋材料与支撑联合重建；可见部分受原片约束，遮挡和精确接触存在歧义',accuracy_accepted=False,user_accepted=False,
        native_source=read(PUBLIC/'jump_contact_1120.json')['native_source'],source_seconds=[float(sec[0]),float(sec[-1])],exposures=len(sec),
        parent=link(PUBLIC/'joint_motion_1121.json'),source_solver=link(TOOLS/'joint_named_refit.py'),material_ledger=link(LEDGER),material_protocol=link(WORK/'named_method.json'),
        contact_and_identity=link(base/'modes.npz'),physical_branches=link(WORK/'support_branches_named_delivery.json'),branch_checks=link(WORK/'branch_feasibility_named_delivery.json'),
        source=link(base/'source.json'),native_fit=link(base/'candidate.npz'),body=link(PUBLIC/'joint_named_1121_body.npz'),blade_trajectory=link(PUBLIC/'joint_named_1121.npz'),
        result=link(base/'result.npz'),viewer=link(base/'viewer3d.json'),launcher=str(base/'START_REFITTED_3D.cmd'),query=str(base/'QUERY_BLADES.cmd'),
        whole_video=video,review=str(WORK/'latest.html'),checks=link(WORK/'latest_metrics.json'),fully_hidden=link(WORK/'named_blind_held.json'),
        hidden_feet=link(WORK/'named_body_visible_held.json'),whole_fit=link(WORK/'named_delivery_whole.json'),native_subframes=link(WORK/'subframes_named_delivery.json'),
        conditional_jump_measures=link(WORK/'conditional_jumps_named_delivery.json'),material_readouts=link(WORK/'named_material_comparison.json'),
        restrictions='One-view calibrated reconstruction and approximate mass/scale; no independently measured three-dimensional endpoints or calibrated timing confidence intervals.')
    metadata.update(ballistic_contact_profiles=link(WORK/'ballistic_contact_profiles.json'),
                    support_alternatives_video=link(base/'support_alternatives.json'))
    write(checked_path(PUBLIC/'joint_named_1121.json'),metadata)
if __name__=='__main__':run()
