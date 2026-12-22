# Inga GURGENIDZE 安卡拉站短节目

正式表演共 10 镜，覆盖单节目原片 00:30.800–03:24.800，对应全场回放 01:14:29.133–01:17:23.167。沿用用户确认的三套机位和原生 1/12800 秒时基。原片共 8,701 个曝光，8,663 帧在全场回放中有双向画面匹配，另 38 帧登记单向最佳匹配。[原节目登记及机位](rebuild_scope.json)

## 2026-12-18 暂定最终版登记（相机与人体双刀轨迹）

### 网格与相机参数暂定最终版 `grid_auto_1218_r1`

2026 年 12 月 18 日，用户指定 `grid_auto_1218_r1`（相机参数 [`camera_auto_1218_r1.npz`](camera_auto_1218_r1.npz)，`SHA-256 = f4fcdb21be7d6d106a3ff8c61e24cd774dc0a20f6b2db025fb17cb3d146d09be`）为本节目网格与相机参数**暂定最终版**，覆盖 S01–S10 原片 `00:30.800–03:24.800`（`PTS 394240..2621440`，`8,701` 帧，零留出）。[暂定最终版登记](provisional_final_1218.json) · [拟合绑定](grid_auto_1218_r1.json) · [复核入口](audit_auto_1218_r1.json) · [全片网格对照视频](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/auto_1218_r1/review/Inga_SP_auto_1218_r1_grid.mp4>)

- **全片复投指标**：3,658,680 条观测零留出参与并逐行复现（中位数 `1.142 px`、`P95 = 4.284 px`、`RMS = 2.276 px`）；8,690 个镜内区间帧间背景光流误差中位 `0.221 px`、`P95 = 0.636 px`、`max = 1.464 px`；8,691 个样条中点偏离 `P95 = 0.196 px`。
- **已知相机与共同场地残差**：沿用冻结共同场地 `lane4_side_1118`，黄色踢脚板底部积冰圆角仍有约 `4–8 px` 表观竖差；长边副机位（S05、S08）同帧双圈 `R2/R3` 间距与主机位 `R3` 存在几何折中（S08 斜视 `R3` 内缘约 `18–22 px` 横差）；S03 低位端机远端 `B2 × lane1` 极浅掠射角（竖向约 `12.9 cm/px`）平面反投对亚像素竖差敏感；S01 `00:36.940–00:36.960` 与 S10 跪姿特写背景弱纹理区段依赖连续样条与邻近观测约束。

### 仓库登记的轨迹 `03ce0c8d3c3b`（`v5_routeA_final`）

[人体与双鞋登记](body_provisional_final_1218.json)、[运动参数包](body_provisional_final_1218.npz)和[续算索引](../../body_fit_continuation.json)指向同一套参数，SHA-256 为 `03ce0c8d3c3b6044e57971e3ec89ee2b485bbeff9d14eaa1f1d1c1d7afe8aed7`。[动作事件配置](body_events_v4.json) · [本地 3D 回放](START_LATEST_3D.cmd)

登记时精修配置的 SHA-256 前缀为 `980c50cd64dc`，当前[精修配置](local_refinement_v4.json)为 `79bb6f594d81`。从当前配置重新拟合时需先核对版本。

### 逐曝光主干复核 `2481ecf9d2ee`（`v6_exposure_mainline`）

2026 年 12 月 21 日的复核使用数据盘 `events/ankara_2026/programmes/inga_gurgenidze_sp/runs/v6_exposure_mainline/` 下的 `coupled_motion.npz`，SHA-256 为 `2481ecf9d2eeeda7001c48200b9a7113508ade088617594981dbbcb3b776fb36`。本版对齐转播右下角计时器  `0:00.000 -> 2:48`（原片 `00:35.660–03:23.660`，`PTS 456448..2606848`，`8,401` 帧，`168.000 s`，SMPL-X 中性裸足身高 `153.0 cm`）。同目录下的 `analysis_report/report.html` 和 `review/inga_gurgenidze_sp_whole_shoe_1080p50.mp4` 分别保存数据报告和全节目整鞋反投影视频。以下指标对应本次 v6 复核。

- **逐曝光通用主干求解摘要**：彻底迁移至与重庆 JGPF 同架构的逐曝光求解主干（`exposure_ptz_pipeline` → `programme_clearance --repair --subdivisions 200 --also-slerp`），消除旧三次 B 样条控制点对高频脚交叉的低通滞后：正/翻转双路 RTMW133 配合二维物理支撑不变量驱动全片无切镜 Viterbi 双腿追踪（纠正 `733` 帧下肢互换与 `319` 帧背向旋转上肢检测）；融合 SAM2 逐曝光靴筒径向掩膜（`44,694` 条轮廓）、`6,858` 视图亚像素钢刃腹板脊线与 `7` 段五指铰接抓刀接触（`MountedHand` + `1 mm` 靴体 SDF）；逐曝光 `guided_detail` + 切镜平滑 `apply_detail` + `16` 子步 `glide_tangents` 后，全片帧中位重投影残差 `P50 = 5.04 px`，`StSq2` 镜 `S08` 帧中位误差 `P50 = 5.06 px / P95 = 10.00 px`、接步双踝二维误差 `P50 = 7.90 px / P95 = 27.30 px`（较旧 B 样条版 `P95 = 52.7 px` 减半），`16` 子步刀刃横向侧滑中位数 `0.277 mm / P95 = 4.629 mm`，`S10` 长焦终姿 `P50 = 13.19 px`。全片 `CCoSp / FCSp / LSp` 各子段均单调逆时针旋转（`1.24–2.25 rev/s`），`3F / 3T / 2A / 3Lz` 腾空质心抛物线 RMS `2.2–4.6 mm`，有效滑行均速 `14.37 km/h`、峰值 `25.3 km/h`、有效滑行距离 `512.6 m`，冰下人体关节 `0 / 8,401` 帧。
- **0.1 ms 连续净空核验与残差说明**：原生三次埃尔米特（含 `stance_local_rate_rad_s`）与网页四元数球面插值各按 `0.1 ms` 核验 `1,680,001` 个时刻，双鞋网格互穿、骨轴穿越及肢体碰鞋均为 `0` 处（`passed = true`），整鞋最低顶点分别为 `-1.592 mm` 与 `-1.801 mm`（最大单帧腕步长 `0.2502 m`，相对求解输出修正超 `1 mm` 共 `1,423` 帧，关节修正 `P50 = 0.00° / P95 = 0.05° / P99 = 6.52°`）。单目视线深度弱可观、`CCoSp` `94.02–94.12 s` 落足过渡 6 帧局部小腿避让、`S09` `201.36–201.96 s` 不透明白裙遮挡下双膝跪转小腿后收避让及上述暂定相机残差仍影响局部三维估计。

## 2026-12-13 冰面修订版 ice_1213

[相机参数](camera_ice_1213.npz) · [登记](grid_ice_1213.json) · [复核入口](audit_ice_1213.json) · [原片、读点和两版投影](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/ice_1213/compare/index.html>) · [分镜检查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/ice_1213/review/index.html>) · [全片叠加](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/ice_1213/review/projection.mp4>)，原片 00:30.800–03:24.800

本版用于冰面定位对照。整体仍保留联合版 `joint_1213g`。沿用冻结的 `lane4_side_1118`、原机位和原片整数 PTS。前版的 3,587,764 条主观测与 2,642,241 条历史记录全部保留，新增 13,788 条浅角度横线和 623 个弧尖，共 6,244,416 条，零留出。历史记录使用原 1210 广告路径。两批读数可能来自同一图像纹理。

| 同一批证据 | joint_1213g | ice_1213 |
|---|---:|---:|
| 主观测 P95，像素 | 4.306 | 4.284 |
| 历史记录按解算站位复投 P95，像素 | 4.819 | 4.797 |
| 主观测中广告超过 10 像素的行数 | 4,851 | 5,103 |
| 横线补读绝对误差中位数，像素 | 1.858 | 1.664 |
| 275 条固定交点反投中位数 / P95，厘米 | 8.30 / 20.00 | 6.82 / 18.38 |
| S03 的 142 条固定交点反投中位数 / P95，厘米 | 10.88 / 25.29 | 7.68 / 26.21 |
| S03 最远 B2 × lane1 的 5 条反投中位数，厘米 | 69.01 | 63.90 |
| S08 的 R3 左右弧尖中点横差绝对值中位数，48 帧，像素 | 34.81 | 21.70 |
| S08 的 R2 同指标，60 帧，像素 | 3.18 | 10.11 |
| 帧间背景位移误差 P95，像素 | 0.745 | 0.758 |

- S04 01:21.880 的 F3–R3 连线 5 个争议点全部降到原残差权重的 5%。全片主观测中共有 12,136 条约束降权，历史包中另有 108 条同帧同线重合，终版另检出 368 条新冲突。
- S03 最远五帧仍差于 R25 的 52.85 厘米。01:01.680–01:01.880 有四帧在旧点左右 175 像素内能读出两侧横线。由这些补读拟合出线心，旧点在其下方 2.19–3.53 像素，投影到线心的绝对竖差中位数从 1.74 降至 1.00 像素。01:02.800 局部无补读，旧点反投仍差 93.09 厘米。S04 主机用前版投影和旧残差还原同一交点的 20 次宽剖面复核位置，反投中位数两版均为 2.26 厘米，单列于 275 条之外。
- S08 早期 30 帧双侧剖面的 R3 中点向左偏差中位数为 34.73 → 33.09 像素。沿用两帧原记录的像素坐标，02:56.720、02:57.040 的右弧尖分别从偏左 19.55、20.94 降至 18.80、17.96 像素。按本次补读坐标，两帧分别偏左 18.80、17.80 像素。R2 和 R3 同时有双侧读数的 21 帧里，两圈都投得过宽，中点间距却偏小，中位数差 43.61 像素。其中 13 帧四处均避开人物框。S04 主机另查 354 帧，R3 中点横差绝对值中位数为 0.60 → 0.61 像素。副机广告退步主要集中在 Ad3，可查看 02:50.060。
- 8,701 个原片曝光和 8,691 个模型中点均已复查。00:36.940–00:36.960 缺可靠背景匹配，332 帧主观测支撑弱。低速窗口中仍有 15 个超过 1 像素。按登记参数逐行复投主观测，沿解算站位偏差完全复现。从初始站位重搜时 292 行差异超过 0.01 像素，105 行超过 1 像素，最大 29.16 像素。
- 对历史包另按前版比较表的初始位置重新寻点，P95 为 4.829 → 4.807 像素，超过 10 像素的记录从 25,471 条变为 25,927 条。表中按本轮各自解算站位复投的结果单独保留。

[同点复算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/ice_1213/compare/paired.csv>) · [历史包两种口径](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/ice_1213/compare/history.csv>) · [275 条交点](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/ice_1213/compare/ground.csv>) · [远端五帧](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/ice_1213/compare/far_B2.csv>) · [主机二十帧](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/ice_1213/compare/main_B2.csv>) · [同帧双圈](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/ice_1213/compare/pair_gap.csv>) · [广告越界变化](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/ice_1213/compare/print_cost.csv>) · [复投核对](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/ice_1213/roundtrip_registered/inga_gurgenidze_sp/verified.csv>) · [重搜差异](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/ice_1213/roundtrip_registered/inga_gurgenidze_sp/restart_difference.csv>)

## 当前工作版 joint_1213g

[相机及观测登记](grid_joint_1213g.json) · [参数](camera_joint_1213g.npz) · [审阅入口](audit_joint_1213g.json) · [原片与三版网格对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/auto_1213/compare/index.html>) · [全片叠加回放](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/joint_1213g/review/projection.mp4>) · [逐镜巡检](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/joint_1213g/review/index.html>)

[自动重建配置](reconstruct.json) 使用与 Jurka 相同的 [lane4_side_1118 冻结场地](rebuild_scope_1118.json)。与 R25 的 1210 场地逐条比对，70 条冰面及围挡路径完全相同。两批广告各按自己的版本解释。共用场地和 R25 的参数、登记与读点均保留。

独立版 `auto_1213` 从另外四个节目的 62 镜、937 张参考画面定位，排除本节目原片，沿用机位分配，不使用 R25 的相机或读点。首尾镜借用同镜的节目外原画辅助定位。联合版在末轮加入全部 2,642,241 条历史记录，与 3,587,764 条新观测共同求解。两批可能重复取到同一纹理，含推断交点。无留出。使用新登记参数按解算站位复投，两批记录逐行复现。全片 8,691 个镜内区间均检查模型中点，00:36.940 到 00:36.960 缺可靠背景匹配。

| 同一批证据复算 | R25 | 独立版 | 联合版 |
|---|---:|---:|---:|
| 新观测 P95，像素 | 5.641 | 4.244 | 4.306 |
| 原记录 P95，像素 | 4.810 | 5.288 | 4.829 |
| 原记录超过 10 像素的行数 | 12,964 | 32,610 | 25,471 |
| 帧间背景位移误差 P95，像素 | 1.032 | 0.715 | 0.745 |
| 低速背景局部漂移超过 1 像素的窗口，共 2,478 个 | 347 | 26 | 15 |
| 275 条原片固定交点反投中位数 / P95，厘米 | 8.62 / 29.97 | 14.72 / 26.23 | 8.30 / 20.00 |

- S09 的 Ad4 JUNIOR 在 03:19.720–03:22.840 取同一批新读数，误差中位数由 13.37 降到 1.26 像素。直接合并旧点会回到 10.42 像素。全片有 16,284 条原记录与可靠笔画方向相反，保留并降权。新观测在 S02、S04、S06 的逐镜 P95 略升。
- S03 的 142 条交点反投中位数由 11.02 降至 10.88 厘米，最远 B2 的 5 条却由 52.85 增至 69.01 厘米。S08 的 R3 内缘在 02:56.720 和 02:57.040 仍向左偏 19.55 和 20.94 像素。S04 的 01:21.880 可见 F3–R3 连线与圆环色带争抢读数。[固定交点逐条对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/auto_1213/compare/fixed_ground.csv>) · [两节目线环冲突局部](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/auto_1213/compare/causes.jpg>)
- 同一个 B2 × lane1 交点，S03 窄剖面 5 个旧点对应的投影偏高中位数从 4.08 增至 5.08 像素，每个竖向像素约 12.86 厘米。原有宽剖面双侧检查在 S03 没有通过点。S04 主机有 20 个宽剖面复核点，联合版反投中位误差为 2.26 厘米，每个竖向像素约 1.60 厘米。主机复核单列，与上表 275 条固定交点分开。[同点两机原画对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/auto_1213/compare/b2-both.jpg>) · [端机五帧](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/auto_1213/compare/far_b2.csv>) · [主机二十帧](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/auto_1213/compare/main_b2.csv>)
- 335 帧新观测支撑弱，S10 的 03:23.760、03:23.840、03:23.920 依靠原记录。低速窗口仍有 S01 5 个、S10 10 个超限。

按[公共流程](../../../../docs/PTZ_RECONSTRUCTION.md)给 `--output` 指定新目录。独立版运行 `--stage all`，联合版运行 `--stage all --use-registered`。本节目原审阅配置仍指向 R25，给联合重建提供历史材料。复查新工作版请用 `audit_joint_1213g.json`。

以下为历史记录。此前按用户要求清除的 6 个回放仍保留当时的视频哈希。

## 长边副机位联合校正

S05、S08 共用长边副机位。R25 在冻结的 1210 场地上加入原片交点、广告纸角与纸边，以及 S08 的 R3 圆弧读数。两个镜头的 1,321 帧和 1,319 对相邻帧均已核对。S08 的 R3 内缘仍有可见偏差。[相机、原片对照和逐帧复核](grid_fit_r25_secondary.json)

## 低位端部冰面反投复核

S01、S03、S07、S10 共用低位机座。冻结 1210 场地，在原片交点、广告、围挡及冰线观测上联合调整镜头。S03 五处冰面交点的 142 个观测中，平面误差中位数从 13.9 降至 10.9 厘米，远端 B2 交点仍有约半米余差。四个镜头的逐曝光、帧间和原片读数见[工作参数登记](grid_fit_r24_low.json)。

## S03 远端围挡复核

原片 01:02.400（PTS 798720）的远端蓝条上沿与接冰边界重新取点。上沿中位误差由 5.25 降至 1.52 像素，接冰边界由 10.51 降至 6.43 像素。在同一列配对量上下沿，投影板高仍比原片少 5.43 像素（中位数）。[相机与逐帧复核](grid_fit_r23_s03.json)

## S03 工作拟合

原片 00:47.400–01:08.960 的 1,079 个曝光共纳入 61,775 个新增读点。01:02.620 的 lane1 中线仍有可见偏差，余差按原片读点登记。四处时间戳的前后对照、原画和每帧检查见[本镜头记录](grid_fit_r22_s03.json)。本次的完整回放为 [R22 视频](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/inga_gurgenidze_sp/fit_1210/Inga_GURGENIDZE_Ankara_SP_R22_1210_1080p50.mp4>)。

## 1210 全镜头拟合

S01–S10 使用同一套 1210 冰面、围挡和广告几何。共纳入 2,569,479 条具名材料原片观测。用同一批原片点和 1210 几何复投，R20 相机与本轮相机的 P95 分别为 5.08 和 4.78 像素。可测背景的相邻帧位移误差 P95 从 1.68 降至 1.33 像素。[相机](camera_grid_1210.npz) · [逐帧实测及局部余差](grid_fit_1210.json)

## R20 历史修正与逐帧复核

在冻结场地上重取 S01–S10 中可见的冰线、靶圈、广告字形和围挡边缘，按原片的实际背景运动复核网格跳动。红点为当帧参与拟合的原片点，紫点为当帧额外复核的原片点。十镜共 1,349,663 个拟合材料点。对 8,701 帧逐帧比较同一批像素，每帧取可辨材料中最大的 P95，按全片再取 P95，R19 为 14.72 像素，R20 为 10.23 像素。其中 478 帧改善超过 5 像素，29 帧变差超过 5 像素。R3 仍采用用户指定的冻结值。[相机](camera_grid_r20.npz) · [原片量测、已知余差和逐帧记录](grid_fit_r20.json)

## R18 逐帧修正

工作相机 R18 已按冻结几何重投 S01–S10 的 8,701 个原片曝光。每帧有单节目时间、全场匹配时间、各层原片残差。另按画面左中右三区保留该区误差最大观测的原片坐标、投影坐标、材料名和横纵偏差。该表共 26,103 行；没有可辨材料的区域保留为空。逐帧索引中的「回放时间」是从原片 00:30.800 起算的节目相对时间。[当前相机与求解绑定](rebuild_scope.json) · [逐帧索引](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/pixel07/framebook/r18/camera_03_frames_index.csv>) · [每帧分区偏差](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/pixel07/framebook/r18/spatial_extremes.csv>)

S03 用原片 F3 双沿和 Lane3 重新拟合后，受检时窗 43 对开放位移的 P95 从 24.30 降到 20.85 像素，01:04.700–01:04.920 的广告横移仍过大。S07 在 02:39.780 修正了卡在搜索边界的 MEIWA 墨边。S08 分开登记横贯画面的红线、局部红印与远处 R4 环带；02:57.040 的 R3 内缘右尖仍与冻结模型相差 38.85 像素。S04 与 S08 的独立观测都支持更窄的灰色环带。当前记录这些余差，继续使用登记的场地几何。[S03 冰线](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/pixel07/s03_lane18/README.md>) · [S07 墨边](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/pixel07/s07_ink18/README.md>) · [S08 材料对应](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/pixel07/s08_lane18/README.md>) · [R3 跨机位复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/pixel07/r3_crossview17/README.md>)

## R16 全节目网格与逐帧检查

8,701 个原片曝光都已解码并与保存的图像哈希核对。逐帧索引给出单节目、全场与网格回放的时间，分层记录有证据的材料以及原片实测偏差。全部曝光另用保存的相机和场地重新绘图，与已编码回放逐帧比较。十镜的原片像素剖面覆盖每帧，局部放大图记录具名材料的身份与遮挡。[逐帧索引](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/pixel07/framebook/r16/camera_03_frames_index.csv>) · [原片位置与网格位置](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/pixel07/framebook/profiles_r16/source_pixels.csv>) · [逐帧重绘核对](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/r16_full/all_frame_reload_verification.json>) · [相机](camera_grid_r16.npz) · [清单](grid_fit_r16.json)

在相同的本轮原片量测上，每帧最差可辨层的 P95 再按全片取 P95，R06、R15、R16 依次为 13.76、9.61、9.50 原片像素。S07 的 866 对开放开发长间隔位移从 R15 的 18.21 降到 8.06 像素。02:41.360–02:41.460 的 JUNIOR 字样位移误差从 23.98 降到 4.74 像素。副机位改正了 R3、R4 或 B1 被读成 Lane 的材料点。S03 的交叉冰线及 S07 的广告下角仍可见旧点误读。[位移原片证据](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/pixel07/s07_long_recheck/README.md>) · [副机位冰线行级裁决](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/pixel07/side_ice_recheck/README.md>)

## R15 全节目网格与逐帧检查

历史回放的首帧对应原片 00:30.800。7,802 个拟合曝光共有 1,268,596 个材料点，另外 899 个曝光按原角色留出。完整回放重新解码核实 8,701 个时间戳。逐帧检查结合图像量测与针对身份、遮挡、运动和大偏差的原片人工复看。[逐帧索引](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/pixel07/framebook/r15/camera_02_frames_index.csv>) · [各层完整读数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/pixel07/framebook/r15/camera_02_frames.csv>)

对每帧各可见层分别取原片像素距离 P95，再取该帧最差的一层，最后在 8,701 帧上取 P95，R06 为 15.35 px，R15 为 9.98 px。可比较的层依该帧能识别的实体而定。S01 的 R2 圈缘垂向系统偏差已纠正；S07 的 MEIWA、ANKARA K 和 Ad1 纸角，S08 末段的 Ad7 纸宽均有原片对照。S08 末帧 I 字在纸面内的相对位置仍相差 1.30 个百分点。较长间隔的 8,164 个开发位移对 P95 从 6.48 增至 7.75 px。该项及副机位的部分冰线继续复核。[分镜分层误差](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/pixel07/framebook/r15/comparison.csv>) · [长间隔开发轨迹](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/joint/r15/development_flow.json>) · [S08 同行纸宽与字形](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/pixel07/s08_balanced/README.md>)

## R06 历史对照

用户指出 R06 全片有可见偏差。以下保留当时的参数、回放和验证记录。[历史相机](camera_grid_1202.npz) · [历史清单](grid_fit_1202.json)

回放 00:00.000 对应原片 00:30.800，末帧对应原片 03:24.800。输出为 2560×1144、50 fps，左侧保留原片和同帧入模点，右侧显示冻结冰场俯视图。7,802 帧有当帧拟合点，另 899 帧保留完整网格。原片 00:58.720 可查 S03 围挡，03:02.500 可查 S08 切镜前的快摇。[帧时钟、音轨与覆盖](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/r06_full/coverage.json>)

已从定稿参数重载全片，并核对输出视频全部 8,701 个帧时间戳。另对每镜首、中、末帧及 486 个投影或绘点数组有差异的曝光重新绘制，逐帧与编码画面核对。三处原声音频对照偏移均为 0 毫秒。922 条场地路径中，777 条至少一次投影进入画幅，242 条路径有同帧入模点。[参数重载](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/joint/r06/public_camera_reload.json>) · [回放重绘核验](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/r06_full/reload_verification.json>) · [逐帧分层覆盖](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/r06_full/path_coverage_layers.json>)

使用原片的 8,701 个显示帧，以整数 PTS 和 1/12,800 秒时基定位。每个镜头独立估计摇摄、俯仰和变焦，同一安装的镜头共享机位参数，冻结的 404 项场地数值逐位保持。四个长边主机位镜头共同重估一个广角畸变系数。S09 的 03:14.640、03:14.660 在画面左缘都能看见同一条灰色冰线，修正后两处原片误差从 8.64、4.43 像素降到 3.31、2.84 像素。[广角复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/joint/r05/edge_domain_recheck.json>)

逐帧回到原片测量黄踢脚板、蓝色围挡顶边、印刷角与字形墨边、冰面漆线和可辨圈缘。8,491 个非保护帧均取得当帧材料，共 1,608,467 条有效读数。同一曝光内按实体和像素间距选取代表点，保留确认角点、两端和专项读数。全场联合相机阶段使用 148,196 对背景位移。末段修正另留出局部运动样本，R06 保存 859,353 个材料点的逐点重投误差和 148,111 对用于拟合的背景位移。训练组有 7,802 帧，开发组有 689 帧。另有每镜 21 帧、合计 210 帧在取点和求解时隔离。[密集取点](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/material/all06/sources.json>) · [逐行与机位核验](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/joint/r06/inputs_verified.json>)

下表的误差均以 1920×1080 原片像素计。曲线列是开发点到同一有限实体曲线的距离 P95，位移列是开发背景特征相邻两帧的位移误差 P95。它们检验的位置和运动不同。相邻时间或相同材料的重复读数可能相关。[曲线复算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/joint/r06/dev_material.json>) · [位移复算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/joint/r06/dev_flow.json>)

| 镜头 | 全镜帧数 | 有入模点的帧数 | 入模材料点 | 开发曲线 P95（px） | 开发位移 P95（px） |
|---|---:|---:|---:|---:|---:|
| S01 | 489 | 430 | 14,307 | 4.42 | 5.28 |
| S02 | 341 | 278 | 39,198 | 4.47 | 2.00 |
| S03 | 1,079 | 960 | 78,383 | 8.99 | 3.61 |
| S04 | 1,512 | 1,363 | 227,378 | 3.77 | 1.52 |
| S05 | 435 | 376 | 19,380 | 8.47 | 5.12 |
| S06 | 2,038 | 1,874 | 257,156 | 5.82 | 1.41 |
| S07 | 809 | 727 | 56,007 | 5.92 | 3.25 |
| S08 | 886 | 804 | 66,543 | 7.59 | 2.30 |
| S09 | 1,014 | 913 | 99,738 | 5.37 | 2.32 |
| S10 | 98 | 77 | 1,263 | 无该组读点 | 2.11 |

S03 在原片 01:08.940 的五个 lane4 读点仍有 29.22 像素的 P90 尾差，同帧围挡上沿与 lane3 的读数更接近投影。S05 在 01:47.260 的 9 个当帧入模点、S08 在 03:01.640 的 7 个当帧入模点，P90 分别为 31.04 和 27.48 像素。全帧表可按原片时间检查各帧材料数和误差，有效样本数较少的帧也单独保留。[最终逐镜材料残差](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/joint/r06/report.json>) · [8,701 帧误差表](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/r06_quality/native_frame_consistency.csv>)

在 32 个另选开发曝光上，以源像素唯一认定的 20 个广告角点二维误差 P95 由 13.70 降到 9.80 像素。S07、S08 的角点改善明显。S05 训练角点仍有 16.73 像素的 P95，S08 同一 R2 冰壶圈的双片源轮廓 P95 为 7.28 像素。S09 在 03:16.580 和 03:19.040 的六个中央红线中点误差 P95 从 6.18 增至 10.25 像素。S01、S10 的跪姿特写缺少固定广告角，沿围挡的水平位置约束较弱。[开发原片读数比较](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/joint/r05/absolute_development_comparison.json>) · [固定角和冰圈](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/joint/r05/anchors_comparison.json>)

全场 C++ / CUDA / cuDSS 联合求解在 111 次试步中接受了 100 次。全片复核又查出 S05 的 01:47.860 和 S07 的 02:41.360 曾有读点误落在蓝带下方的广告纸边。回原片重读蓝带上下沿后，这两帧全部入模点的 P90 分别由 54.10 降至 5.39 像素、由 38.04 降至 3.37 像素。[逐帧原片纠错](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/material/gap_rails06/verification.json>) · [蓝带误差前后对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/joint/r06/rail_edge_comparison.json>)

S08 仅在 03:02.240–03:02.560 的 17 帧重估快速摇摄。03:02.500 至 03:02.520，同一块 Ad7 蓝白纸边在九条原片扫描行的横移中位数为 54.33 像素，模型由 27.35 修正为 55.33 像素。该段预留的 78 对运动读数 P95 由 33.75 降为 8.58 像素，16 个固定角点 P95 由 32.45 降为 19.09 像素。三套机位和其余 8,684 帧的投影状态逐值核对一致。局部求解 21 次试步接受 15 次，全场和局部求解均因代价改善停滞结束，未达数值收敛判据。R06 按最终相机重求曲线站位，859,353 个入模点均能有效投影，冰面、围挡、广告误差 P95 分别为 6.69、4.40、4.69 像素。[九条原片扫描行](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/r05_quality/s08_ad7_source_edges_18224_18256.json>) · [局部运动留组检查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/joint/r06/s08_spatial_dev_flow.json>) · [求解状态与分镜残差](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/joint/r06/report.json>)

### 定稿后的保护区核验

每镜取一个保护时刻，每个时刻及其前后各 0.20 秒不参与拟合。在 R05 首次打开封存组时核验了 55 个有唯一实体绑定的源像素读数。44 个落入事先按标注不确定度设定的限值，P50 为 2.11 像素，P90 为 6.61 像素。这些读数主要覆盖围挡底边、蓝带上沿和红色中央直线，同一物理边上的多点具有相关性。R06 的场地、共享机位和这 210 帧从首行到末行读出所依赖的样条控制值均逐位相同，沿用此次核验。[冻结源像素与判据](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/held_frozen_scene_binding.json>) · [每点原始坐标、回投和误差](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/r05_quality/held_check.json>)

| 镜头 | 保护时刻（原片） | 限内读数 / 已核读数 | 最大误差（px） |
|---|---:|---:|---:|
| S01 | 00:39.420 | 6 / 6 | 2.67 |
| S02 | 00:44.720 | 5 / 6 | 5.15 |
| S03 | 00:58.720 | 0 / 6 | 10.50 |
| S04 | 01:33.400 | 6 / 6 | 1.88 |
| S05 | 01:44.660 | 3 / 3 | 3.25 |
| S06 | 02:07.620 | 5 / 5 | 3.91 |
| S07 | 02:31.420 | 6 / 6 | 4.77 |
| S08 | 02:55.480 | 6 / 6 | 4.91 |
| S09 | 03:19.460 | 4 / 8 | 37.91 |
| S10 | 03:24.420 | 3 / 3 | 9.29 |

S03 的蓝带上沿和踢脚板下沿均投得偏高，六处偏差为 4.62–10.50 像素。S09 的三个冻结中点给出 12.22、33.92、37.91 像素的曲线距离。放大同一原片后，按整条红色色带重新比较左右两侧，在三处扫描高度量得带宽约 124、168、164 像素。R05 均投在带内，较重新量得的中点横向偏左 7.6、5.3、10.5 像素；原先两个较低位置的冻结点偏在红带左半。事后复读单独保留，上表使用原冻结读数。[S03 围挡对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/r05_quality/s03_58.720_frozen_pair.jpg>) · [S09 原片色度剖面](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/r05_quality/s09_199.460_chroma_profiles.jpg>) · [宽带复读](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/fit_1202/review/r05_quality/postfreeze_red_band_diagnostic.json>)

## 节目时间与机位

两列时间都包含首末显示帧。开场音乐渐入，选 00:30.800 作为起点；右下角在 00:36.000 淡入 0:00，00:36.660 首次显示 0:01。03:23.660 首次显示并停在 2:48，随后低头跪姿保持至所选末帧 03:24.800 附近。首镜实际从 00:27.200 切入，末镜在表演结束后继续拍到 03:32.680。

| 镜头 | 单节目原片（50 fps） | 全场回放（60 fps） | 确认机位 |
|---|---|---|---|
| S01 | 00:30.800–00:40.560 | 01:14:29.133–01:14:38.900 | 低位端部 |
| S02 | 00:40.580–00:47.380 | 01:14:38.917–01:14:45.717 | 长边主机位 |
| S03 | 00:47.400–01:08.960 | 01:14:45.733–01:15:07.300 | 低位端部 |
| S04 | 01:08.980–01:39.200 | 01:15:07.317–01:15:37.550 | 长边主机位 |
| S05 | 01:39.220–01:47.900 | 01:15:37.567–01:15:46.233 | 长边副机位 |
| S06 | 01:47.920–02:28.660 | 01:15:46.250–01:16:27.017 | 长边主机位 |
| S07 | 02:28.680–02:44.840 | 01:16:27.033–01:16:43.200 | 低位端部 |
| S08 | 02:44.860–03:02.560 | 01:16:43.217–01:17:00.917 | 长边副机位 |
| S09 | 03:02.580–03:22.840 | 01:17:00.933–01:17:21.217 | 长边主机位 |
| S10 | 03:22.860–03:24.800 | 01:17:21.233–01:17:23.167 | 低位端部 |

单节目 8,701 帧逐帧与全场回放的 10,443 个显示帧比较。9 个切点均核过两份原片的切前末帧和切后首帧。8,663 个单节目帧在双向画面比较中互为最佳匹配；开头跪姿段的 37 帧及 01:39.500 的 1 帧存在镜头内对应歧义。

## 机位判别依据

- **S01**　跪姿特写随起身逐渐拉宽，玻璃门、围挡圆徽和 SPOR TOTO 在同一镜内显露。00:39.920 与已登记端部画面匹配出 135 个特征内点。
- **S02**　切至可见整组冰壶圈与远侧围挡的宽景，00:43.980 与长边主机位参考得到 309 个特征内点。
- **S03**　切入 WYNDHAM 一侧近景，后续带到对侧看台。00:58.200 的一组围挡参照在固定端部安装上的检验点 P90 为 3.34 px，主、副机位为 31.68、58.50 px。
- **S04**　围挡广告、红白席位、冰壶圈与贯穿画面的冰线同时可辨。01:34.080 与主机位参考得到 312 个特征内点。
- **S05**　切至冰壶圈近景，随后跟到玻璃墙与转角蓝色立牌。01:44.200 的 88 点围挡参照中，副机位检验点 P90 为 3.33 px，主机位 17.32 px，端部 27.70 px。
- **S06**　先见远侧看台，再随摇镜带到端部围挡；01:53.620、02:08.300、02:21.760 三处分开取样，均以长边主机位的静态特征匹配最高。
- **S07**　切入转角广告和玻璃门同时入画的视角。02:30.940 的一组 78 点围挡参照，端部检验点 P90 为 1.57 px，主、副机位为 88.81、103.78 px。
- **S08**　沿对面长边广告作近景跟拍。02:54.920 的 125 点围挡参照，副机位检验点 P90 为 1.73 px，主机位 10.98 px，端部 44.72 px。
- **S09**　镜头从场角逐渐拉宽，再跟到中央红线上的终姿。03:20.000 的 148 点围挡参照，主机位检验点 P90 为 0.83 px，副机位 8.10 px，端部 38.93 px。
- **S10**　切至与开场相似的跪姿特写。表演段内场地纹理少；沿同一未切镜头看到起身后的蓝色广告，在 03:26.300 和 03:29.400 分别匹配到端部参照的 123 和 223 个特征内点。

## 场地、片源与核查材料

本节目冻结当前赛事登记的 404 项场地数值、922 条路径及 26 个已定位广告实例。场地数值、结构、数值数组和版本均已校验，场地参数在本节目设为固定。[联合登记](../../scene/s14_boards_1118.json) · [场地数值](../../scene/field/lane4_side_1118.npz)

- 带原声的单节目 1080p50 原片　`D:\CodexData\RinkSpace_Data\events\ankara_2026\media\originals\pg4-SZqS0gk.mp4`
- 全场 1080p60 回放　`D:\CodexData\RinkSpace_Data\events\ankara_2026\media\originals\oxXu1avhrvs.mp4`
- [十镜头代表帧](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/intake_1202/shot_representatives.jpg>) · [切点对照 1–5](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/intake_1202/cut_pairs_1.jpg>) · [切点对照 6–9](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/intake_1202/cut_pairs_2.jpg>) · [逐帧对应表](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/intake_1202/frame_correspondence.csv>)
