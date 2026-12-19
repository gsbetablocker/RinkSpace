# 冈田芽衣短节目

<a id="当前完整取点修复版"></a>
当前 [s14_boards_1118](s14_boards_1118.json) 使用 [赛事共同几何](../../README.md#暂定最终版本)及本节目[相机参数](camera_lane4_side_1118.npz)。整片视觉验收待完成。

## 源与范围

| 内容 | 权威记录 |
|---|---|
| 单节目原片、SHA、下载表征与全场源对应 | [源选择](primary_source_selection.json)，1920×1080、50 fps、原生时基 `1/12800` |
| 处理范围和物理切镜 | [节目范围](rebuild_scope.json)，S01–S09，首末 PTS 283136、2415104 |
| 共同冰场、广告与取点定义 | [场景索引](../../scene/README.md) |
| 三台物理机位的型号与安装事实 | [人工确认](../../model_constraints/camera_hardware/user_camera_mount_and_height_20261006_v4.json) · [安装配置](../../../../configs/camera_hardware/okada_sp_installations_z190_v1.json) |

<a id="analysis-start"></a>
### 统一节目起点

拟合、网格交付和节目分析从原片 **22.120 秒，PTS 283136** 开始，与 [demo 计时零点](outro_stats.json)一致。19.960 秒准备画面用于开场姿势与定位辅助。S01 处理段为 22.120–44.960 秒、1,143 个曝光，物理镜头从 20.020 秒开始。完整 S05 为 74.140–101.640 秒、1,376 个曝光，其中 76.000–95.000 秒、951 个曝光是历史旋转检查窗口。节目末帧为 188.680 秒，排他终点为 188.700 秒。

## 人体与足鞋结果

### 2026-12-17 原片复查版 `25c5cd00ff7c`

[当前登记](body_provisional_final_1217b.json) · [五套验收](../../SOURCE_REVIEW_1217.md) · [本地回放](START_LATEST_3D.cmd)

原片 8329 个曝光。逐段对照前版 145 帧复查标记及跳跃衔接，共 212 帧。修正幅度超过 1 mm 的曝光共 274 帧。保留前版标记和大幅调整的相邻帧，共 186 帧提示存疑，102 帧下肢推断。接触先验沿用原始拟合。遮挡、手与鞋重叠、左右身份、深度和尺度仍影响估计。全程提供连续水平速度，存疑帧不用于峰值筛选。 原生与网页插值分别按 0.1 ms 核验 1665601 个时刻，整鞋最低 -1.82 和 -1.82 mm，未检出越过 −3 mm 筛查线。

### 2026-12-17 复查前版本 `deb1e895b4aa`

[前版登记](body_provisional_final_1217.json) · [五套验收](../../REVALIDATION_1217.md) · [本地回放](START_LATEST_3D.cmd)

原片 8329 个曝光。保留全片原始观测拟合，约束局部姿态与鞋刀。原生模型与网页插值各按 0.1 ms 采样 1665601 次，未检出双鞋网格穿越、受检骨轴穿越、手臂或对侧腿骨轴与鞋具相交。整鞋最低顶点相对模型冰面分别为 -1.817 和 -1.818 mm。网页按原片曝光播放，帧间检查采用线性位移和四元数球面插值。相对 12 月 16 日登记版，单关节最大改动 27.3 cm。较大改动、腕点跳变、复查片段和相邻曝光共 145 帧标记姿态复查，另有 102 帧下肢推断，两类可重叠。接触概率沿用源拟合先验，遮挡下的左右身份、深度、实际触冰与绝对尺度仍不确定。

### 2026-12-16 前版 `b30704a0b485`（`v4_local_b10d_p0_fix`）

2026 年 12 月 16 日，用户将 `b30704a0b485`（运行目录 `runs/v4_local_b10d_p0_fix/`）指定为冈田芽衣短节目人体与整鞋双刃轨迹的新**暂定最终版**，替换 2026-12-15 前版 `5d7fa230fbf2`（作为 `previous_registration` 原件保留）。[暂定最终版登记](body_provisional_final_1216.json)（运动包 [`body_provisional_final_1216.npz`](body_provisional_final_1216.npz)，`SHA-256 = b30704a0b485e0c482270bfb84bf42455b3a30daae216f75d0a34cee09ab452b`）在冻结相机 [`camera_lane4_side_1118.npz`](camera_lane4_side_1118.npz) 与共同冰场 `lane4_side_1118` 上覆盖 `S01–S09`（原片 `00:22.120–03:08.680`，`PTS 283136..2415104`，共 `8,329` 帧零留出），SMPL-X 中性裸足网格身高 `152.67 cm`。默认 [3D 回放](START_LATEST_3D.cmd)、[全节目 3D 播放](START_REFITTED_3D.cmd)、[当前回放与参数索引](../../body_fit_continuation.json)与[连续轨迹查询](../../../../calibration/program_tracking/body_tracking/registered_motion.py)均已绑定该版本。[声明式精修配置](analytics_refinement_v4.json) · [动作事件定义](body_events_v4.json) · [前版局部精修配置](local_refinement_v4.json)

- **相对 1215 版的声明式收尾精修与验证摘要**：在 `1215` 版（`5d7fa230fbf2`）基础上，通过公共耦合精修器 [`coupled_local_refiner.py`](../../../../calibration/program_tracking/body_tracking/coupled_local_refiner.py) 完成：(1) `FCSp4`（`[53.40, 62.60]s`）施加近端视线呼吸阻尼（`los_std` 压至 `6.3 cm`），并在画面下沿裁切出画的抓刀段锁定 `[58.00, 62.40]s` 抓刀手靴闭合、将右支撑刃渐进跖屈贴回冰面（消除稳态旋转 `>25 mm` 浮冰）；(2) 抹平 `[127.00, 129.00]s` 直播丢帧邻域单帧毛刺与 `[131.50, 134.80]s` 交叉步局部速度尖峰（全片非跳质心加速度峰值降至 `13.48 m/s²`）；(3) 经骨盆共旋分角线双靴净空与增量 B 样条回投，全片 `16,657` 个原生曝光与帧间 `10 ms` 中点时刻双靴刚体三维三角网格互穿 `0 / 16,657` 处，`<-3 mm` 穿冰 `0` 帧，踝-鞋刚体位置闭合误差 `< 0.003 mm`。

### 2026-12-15 前版暂定最终版 `5d7fa230fbf2`（`v4_local_refined`）

2026 年 12 月 15 日指定的上一版暂定最终版 `5d7fa230fbf2`（运行目录 `runs/v4_local_refined/`）作为 `previous_registration` 对照基线保留。[2026-12-15 前版登记](body_provisional_final_1215.json)（运动包 [`body_provisional_final_1215.npz`](body_provisional_final_1215.npz)，`SHA-256 = 5d7fa230fbf2e20ab97fd2b8ce4911cd3c8f27a400749c8bb0d2ee140016768b`）在冻结相机 [`camera_lane4_side_1118.npz`](camera_lane4_side_1118.npz) 与共同冰场 `lane4_side_1118` 上覆盖 `S01–S09`（原片 `00:22.120–03:08.680`，`PTS 283136..2415104`，共 `8,329` 帧零留出）。

- **局部精修与足靴装配终检摘要**：基于继承标定整鞋高度（踝心至冰面钢刃高 `15.59 cm`、外底长 `22.68 cm`、钢刃实长 `24.88 cm`）的 `v4_general_adaptive` 全局耦合基底（`2abe6da45cd4`），逐批完成 `b1`–`b8` 局部精修与足靴对齐：(1) 接入 `fit_v11/` 全量原生 `PTS` 实测读点与 `100 Hz` 相机视线深度序，清除全片交叉压步、步法交叠、`5` 处直播丢帧跳步及切镜处的左右脚互换与叠层跳变；(2) 校准全部计分跳跃（`3F+3T`、`2A`、`3Lz`）抛物线弹道与三组旋转（`FCSp4`、`LSp4`、`CCoSp4`）逆时针单调连续相位、浮腿公转衔接及抓刀闭合；(3) 还原 `S09` 侧卧拖刀弓步（后伸右腿直膝、右靴真内侧翻平贴冰面、钢刃水平且与人体轨迹近似垂直）及 `S01` 开场站姿与起转（基于 `19.960s` 副机位双目三角化的右刀平刃承重 + 左刀后交叉足尖点冰站定保持，以及 `23.02–24.04s` 逆时针自然解交叉转身）；(4) 完成 `18` 个局部窗口去异动与三维防穿模收口（消除切镜/批次边界上肢瞬跳、旋转入转右臂穿肋廓、跪冰右手指穿冰、落冰及跨步冰刀/小腿互穿）；(5) 补回 `T_FB` 脚踝—鞋靴局部安装偏角（左 `11.10°`/右 `13.92°` 正交规范变换）、收平鞋内脚趾关节 `≤ 2.0°`、非凸鞋面与外底无缝贴合至 `93.61 / 93.51 mm` 对称外宽并启用 `saved_coefficients` 鞋筒微屈，全片 `8,329` 帧 3D 播放器裸脚与踝口穿出 `0` 帧、`16,657` 个曝光与帧间中点时刻双靴三维三角网格互穿 `0` 处（最小顶点间距 `8.49 mm`）。

### 历史登记基线

2026 年 12 月 3 日指定的上一版暂定最终版 `a2257c1c` 保持原件不动，作为 `previous_registration` 对照基线保留。[2026-12-03 历史登记](fit_v11/local_review_a2257c1c.json)

本版在[前版 `d39ec1f8`](fit_v11/layback_hold_1203.json)上逐处修订了 12 段，涉及 185 个曝光。02:41.080–02:45.410 的躬身转至贝尔曼沿用前版。登记内附逐帧核查表、整片原片回投，以及穿模、支撑高度和落冰转换的剩余偏差记录。

此前的暂定最终状态为 [`source_checked_motion`](fit_v11/whole_pose_1122.json)，于 2026-11-23 指定。连续轨迹覆盖 S01–S09 的 8,329 个原生曝光，原片 00:22.120–03:08.680。人体与双鞋刀共用源时间、`s14_boards_1118` 相机和共同冰场。

- [全节目 3D 播放](START_REFITTED_3D.cmd)与[连续轨迹查询](../../../../calibration/program_tracking/body_tracking/registered_motion.py)使用同一登记。查询接受原片秒数，返回 55 个人体节点、每鞋 6 个材料节点、双刀中心线，并可展开人体与鞋的表面。
- [11 月 23 日的历史登记](fit_v11/whole_pose_1122.json)注明带原声及源时间戳的 1080p 回投范围。`programme_review` 与 `blade_motion_review` 分别记录全身和双刀复核，`previous_registration` 指向前一版。[播放器说明](../../../../docs/RESULTS_3D_PLAYER_ZH.md)
- 11 月 23 日版本的全片工程回投检查记录显示，原片 01:42.580 与 03:05.740 仍有膝姿异常，3Lz 仍有局部腕部回投误差。单机位深度、条件尺度和真实接冰尚待独立验证。

## 有界结果与人工确认

| 对象 | 确认范围 |
|---|---|
| `joint_review_1113` | 2026-11-13 的历史暂定最终拟合。[登记](fit_v11/provisional_final_1113.json) |
| 历史九镜头 `joint_mount_flex` | 2026-11-01 用户认为网格贴合基本满意，局部仍有偏差。反馈绑定[当时的完整状态](fit_v11/camera_review_mount_flex.json) |
| 六镜头 Lane 基线 | 用户认为该冻结版本的网格贴合基本满意。该状态为 927,425 点、4,463 个曝光，冻结状态 SHA-256 为 `54234d25cbf3e8d03dc3d52fdef5d367aa87ce59889cccd904ad1303ac175473`。[参数](native_lane_source_parameters.npz) |
| S01／S04 等轴焦距基线 | 用户认可这两镜头的网格贴合，冻结状态 SHA-256 为 `c7bf576dc92a635fb254633c8fb1da1ce02f309cc42e2dba2d11fd72bf7c00c4`。同版另做了居中主点对照 |
| 单曝光材料对照 | [Ad5 矩形](ad5_rectangle_review.json)限 S05 原片 99.520 秒，用户看不出新旧变化。[Ad2 O 边界](ad2_o_review.json)限原片 25.000 秒，保留原 UV，未纳入拟合 |

各项人工意见按其对应的画面、源曝光和保存状态解释。

<a id="s01s04-当前同机位联合输入"></a>
<a id="legacy-maintenance"></a>
<a id="来源与历史导航"></a>
## 历史索引

<a id="2026-11-02-历史版本"></a>
2026-11-02 的 `camera_solver_refined_1102` 保留为历史暂定最终拟合。该版本在代价进展停滞时结束，局部运动偏差及光学、读出限制见[历史绑定](fit_v11/camera_solver_refined_1102.json)和[历史复核](fit_v11/camera_solver_refined_1102_review.json)。

<a id="whole-programme-body"></a>
<a id="whole-programme-actions"></a>
<a id="structure-camera-1108"></a>
<a id="lsp-s09-source-repair-1109"></a>
<a id="skate-evidence-1109"></a>
<a id="人体整合与根轨迹对照2026-11-04未验收"></a>
<a id="s05-与动作中间结果导航"></a>
### 历史人体候选导航

| 历史对照 | 结果绑定 |
|---|---|
| 近期全片与四跳对照 | [固定安装与支撑](fit_v11/mounted_skates_1121.json) · [联合重建](fit_v11/joint_named_1121.json) · [鞋刀轮廓失败复核](fit_v11/whole_motion_review_1121.json) · [四段刀轨](fit_v11/jump_blades_1120.json) |
| 轨迹基线 | [身体姿态](fit_v11/body_pose_1120.json) · [换足与滑行](fit_v11/body_transfer_1119.json) · [跨曝光连续性](fit_v11/body_continuity_1119.json) · [动作时间轴](action_timeline_1119.json) |
| 1106／1107 轨迹与动作 | [1106 轨迹](programme_trajectory_1106.json) · [1107 轨迹与尺度／深度](programme_trajectory_1107.json) · [动作修订](programme_action_finish_1107.json) |
| 1108／1109 结构、鞋刀与全片复核 | [结构及相机](programme_structure_camera_1108.json) · [鞋刀证据](programme_skate_evidence_1109.json) · [九镜头复核](programme_full_review_1109.json) · [独立双鞋失败记录](independent_shoes_review_1109.json) |
| 1112 整鞋与 1113 开场方向实验 | [1112 绑定](skate_video_1112/record.json) · [1113 开场及方向](skate_video_1112/audit_followup_1113.json) · [实验方法](https://github.com/gsbetablocker/RinkSpace/blob/55ebfc07cc4e1bae2a3a9f560586adf0de467dd7/experiments/skate_video_v1/README.md) |
| 1113 整鞋复核 | [运动控制](skate_video_1112/whole_skate_pro_1113_controls.npz) · [来源、状态与偏差](skate_video_1112/whole_skate_pro_review_1113.json) |
| S05 源轮廓和条件支撑 | [源结构](spin_source_structure_1106_audit.json) · [软支撑对照](spin_support_correction_1106_audit.json) |
| S01、开头与足鞋 | [S01 全身](body_fullbody_1102.json) · [开头时序](opening_timing_1103.json) · [开头动态失败](opening_motion_1103.json) · [足鞋穿戴](boot_integration_1102.json) · [参数字段与身份](body_parameters_1103_fields.json) |

<a id="原生工程对照"></a>
[原生工程与来源源码](source_datasets/feature_refinement_1101/source_code.json) · [原片取点检查](source_reader_audit.json) · [历史六镜头试验](fit_joint6/status.json) · [历史九镜头失败快照](review/README.md)

逐轮诊断、撤回记录、失败原件与人工意见可按各自的结果绑定追查。
