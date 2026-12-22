# Jessica JURKA 安卡拉站短节目

按开场配乐至终姿取单节目 00:34.220–03:27.640，对应全场 02:32:46.150–02:35:39.717。表演内有 11 个切点，覆盖 12 个镜头、8,672 个 50 fps 原片显示帧。2026 年 12 月 4 日，用户已确认以下全部 12 镜的机位。

两列均含镜头首、末显示帧。首尾两镜列出所选表演范围。

| 镜头 | 单节目 1080p50 | 全场 1080p60 | 确认机位 |
|---|---|---|---|
| S01 | 00:34.220–00:38.600 | 02:32:46.150–02:32:50.533 | 低位端部 |
| S02 | 00:38.620–00:59.760 | 02:32:50.550–02:33:11.717 | 长边主机位 |
| S03 | 00:59.780–01:07.720 | 02:33:11.733–02:33:19.667 | 长边副机位 |
| S04 | 01:07.740–01:13.300 | 02:33:19.683–02:33:25.250 | 长边主机位 |
| S05 | 01:13.320–01:22.800 | 02:33:25.267–02:33:34.750 | 低位端部 |
| S06 | 01:22.820–01:53.680 | 02:33:34.767–02:34:05.667 | 长边主机位 |
| S07 | 01:53.700–01:58.940 | 02:34:05.683–02:34:10.933 | 长边副机位 |
| S08 | 01:58.960–02:10.800 | 02:34:10.950–02:34:22.800 | 低位端部 |
| S09 | 02:10.820–02:40.720 | 02:34:22.817–02:34:52.717 | 长边主机位 |
| S10 | 02:40.740–02:59.680 | 02:34:52.733–02:35:11.733 | 低位端部 |
| S11 | 02:59.700–03:24.500 | 02:35:11.750–02:35:36.533 | 长边副机位 |
| S12 | 03:24.520–03:27.640 | 02:35:36.550–02:35:39.717 | 长边主机位 |

## 计时和机位依据

00:34.220 配乐起，约 00:34.600 展臂；右下角 00:35.300 可辨 0:00，00:35.940 跳至 0:01，03:24.820 首次显示并停在 2:50。S01 在 00:31.700 已切入。S12 在停表前切入，终姿保持到约 03:27.640，随后收臂；镜头继续至 03:31.500 切出。

S11 的三处机位对照中，24 组参考画面有 22 组支持长边副机位。S12 是终姿近景，同镜延续至收势后；03:30.540 的广告字形与 55 个参考点支持长边主机位。

逐帧使用 1/12800 秒和 1/15360 秒两套原生时基。8,671 帧的双向最近画面一致；单节目 02:59.800 的最佳全场帧反向匹配到单节目 02:59.780，两个显示帧都在 S11 内。

节目固定使用赛事登记 s14_boards_1118 中的 lane4_side_1118，404 项冰场数值已核对哈希。整数 PTS、逐镜头依据和本地片源见[节目登记](rebuild_scope.json)。

## 2026-12-18 暂定最终版登记（相机与人体双刀轨迹）

### 网格与相机参数暂定最终版 `grid_auto_1218_r1`

2026 年 12 月 18 日，用户指定 `grid_auto_1218_r1`（相机参数 [`camera_auto_1218_r1.npz`](camera_auto_1218_r1.npz)，`SHA-256 = 7069ae54ea1ba81466f7e6bcadc165a5089e391729ed1cf8c00177bce469ab9f`）为本节目网格与相机参数**暂定最终版**，覆盖 S01–S12 原片 `00:34.220–03:27.640`（`PTS 438016..2657792`，`8,672` 帧，零留出）。[暂定最终版登记](provisional_final_1218.json) · [拟合绑定](grid_auto_1218_r1.json) · [复核入口](audit_auto_1218_r1.json) · [全片网格对照视频](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/auto_1218_r1/review/Jurka_SP_auto_1218_r1_grid.mp4>)

- **全片复投指标**：3,892,997 条观测零留出参与并逐行复现（中位数 `1.097 px`、`P95 = 4.480 px`、`RMS = 2.275 px`）；8,660 个镜内区间帧间背景光流误差中位 `0.268 px`、`P95 = 0.683 px`、`max = 1.562 px`（S02–S12 全部镜内区间 `<= 1.338 px`）；样条中点偏离 `P95 = 0.176 px`。
- **已知相机与共同场地残差**：沿用冻结共同场地 `lane4_side_1118`，黄色踢脚板底部积冰圆角仍有约 `4–8 px` 表观竖差；长边副机位（S03、S07、S11）同帧双圈 `R2/R3` 间距与主机位 `R3` 存在几何折中（S03 斜视 `R3` 弧尖中点约 `11–20 px` 横差）；S01 `00:35.260` 开场长焦起滑快摇保留 1 个区间 `1.562 px` 光流瞬态残差；S09 `02:14.7–02:17.3` 远端宽红带穿浅色横纹交界处存在局部线段偏移，S12 终姿半身近景无冰面读点、仅由围挡与广告约束。

### 仓库登记的轨迹 `368978a6ada7`（`v5_routeA_final`）

[人体与双鞋登记](body_provisional_final_1218.json)、[运动参数包](body_provisional_final_1218.npz)和[续算索引](../../body_fit_continuation.json)指向同一套参数，SHA-256 为 `368978a6ada7948a242eedc0dc224d38d6b3f14eb2996e7a5cd53a8bf5c950ee`。[动作事件配置](body_events_v4.json) · [本地 3D 回放](START_LATEST_3D.cmd)

### 逐曝光主干复核 `8c288c611921`（`v6_exposure_mainline`）

2026 年 12 月 21 日的复核使用数据盘 `events/ankara_2026/programmes/jessica_jurka_sp/runs/v6_exposure_mainline/` 下的 `coupled_motion.npz`，SHA-256 为 `8c288c611921fc78e3dfe9232218fc4c19d6226a36f1d13751d77c706f33d02a`。本版对齐转播右下角计时器  `0:00.000 -> 2:50`（原片 `00:34.940–03:24.820`，`PTS 447232..2621696`，`8,495` 帧，`169.880 s`，SMPL-X 中性裸足身高 `159.0 cm`）。同目录下的 `analysis_report/report.html` 和 `review/jessica_jurka_sp_whole_shoe_1080p50.mp4` 分别保存数据报告和全节目整鞋反投影视频。以下指标对应本次 v6 复核。

- **逐曝光通用主干求解摘要**：彻底迁移至与重庆 JGPF 同架构的逐曝光求解主干（`exposure_ptz_pipeline` → `programme_clearance --repair --subdivisions 200 --also-slerp`），消除旧三次 B 样条控制点对高频脚交叉的低通滞后：正/翻转双路 RTMW133 配合二维物理支撑不变量驱动全片无切镜 Viterbi 双腿追踪（纠正 `510` 帧下肢互换/地面重检与 `134` 帧背向旋转上肢检测，并按无标注原画纠正 `FCSp` `105.70–107.78 s` 仰身燕式无抓刀、`107.84–110.10 s` 左手抓左刀）；融合 SAM2 逐曝光靴筒径向掩膜（`19,177` 视图）、`8,013` 视图亚像素钢刃腹板脊线与五指铰接抓刀接触（`MountedHand` + `1 mm` 靴体 SDF）；逐曝光 `guided_detail` + 切镜平滑 `apply_detail` + `16` 子步 `glide_tangents` 后，全片帧中位重投影残差 `P50 = 4.34 px / P95 = 24.99 px`，`StSq4` 镜 `S10` 帧中位误差 `P50 = 3.91 px / P95 = 12.81 px`、接步双踝二维误差 `P50 = 8.11 px / P95 = 25.59 px`，`16` 子步刀刃横向侧滑中位数 `0.234 mm / P95 = 2.171 mm`，`S01 / S12` 半身画面骨盆与画外双靴平稳贴冰。全片 `FCSp / SSp / CCoSp` 各子段均单调逆时针旋转（`1.32–2.41 rev/s`），`3T+3T / 2A / 3Lz / 劈叉跳` 腾空质心抛物线 RMS `1.1–5.3 mm`，有效滑行均速 `13.98 km/h`、峰值 `25.4 km/h`、有效滑行距离 `537.1 m`，冰下人体关节 `0 / 8,495` 帧。
- **0.1 ms 连续净空核验与残差说明**：原生三次埃尔米特（含 `stance_local_rate_rad_s`）与网页四元数球面插值各按 `0.1 ms` 核验 `1,698,801` 个时刻，双鞋网格互穿、骨轴穿越及肢体碰鞋均为 `0` 处（`passed = true`），整鞋最低顶点分别为 `-1.379 mm` 与 `-1.801 mm`（最大单帧腕步长 `0.2501 m`，相对求解输出修正超 `1 mm` 仅 `759` 帧，关节修正 `P50 = 0.00° / P95 = 0.00° / P99 = 1.07°`）。单目视线深度弱可观、`CCoSp` `200.66–200.74 s` 蹲转子段切换 4 帧浮腿局部避让、`S01/S12` 半身画面下肢推断（`125` 帧）及上述暂定相机残差仍影响局部三维估计。

## 2026-12-13 冰面修订版 ice_1213

[相机参数](camera_ice_1213.npz) · [登记](grid_ice_1213.json) · [复核入口](audit_ice_1213.json) · [原片、读点和两版投影](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/ice_1213/compare/index.html>) · [分镜检查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/ice_1213/review/index.html>) · [全片叠加](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/ice_1213/review/projection.mp4>)，原片 00:34.220–03:27.640

本版用于冰面定位对照。整体仍优先使用 1213d。两版共用 `lane4_side_1118` 和原片时基，12 镜 8,672 帧，8,660 个镜内区间均核对了背景和模型中点。全部 3,815,918 条前版观测逐行保留，另在原片补读 24,369 条横线和 239 个弧尖，共 3,840,526 条，零留出。

| 原片同点复算，单位为像素 | 1213d | ice_1213 |
|---|---:|---:|
| 原观测 P95 | 4.456 | 4.466 |
| 低位端机横线补读绝对误差中位数 | 1.908 | 1.528 |
| S03 的 R3 左右弧尖中点横差绝对值中位数，18 帧 | 19.87 | 10.87 |
| S07 的 R3 同指标，19 帧 | 16.55 | 9.70 |
| S03 的 R2 同指标，20 帧 | 4.88 | 10.99 |
| S07 的 R2 同指标，3 帧 | 1.92 | 9.19 |
| 原广告误差超过 10 像素的行数 | 4,262 | 4,485 |
| 帧间背景位移误差 P95 | 0.712 | 0.708 |

- S02 00:40.520 的 F3–R3 连线有 5 个争议点，全部降到原残差权重的 5%。全片共 13,070 条约束降权，终版另检出 254 条新冲突。S01、S05、S08、S10 的低角度横线中位差和 P95 均下降。S05 广告超 10 像素的读数由 488 增至 551 条，可查看 01:13.980 的 Ad20。
- S03 同帧能读到 R2、R3 双侧的 4 帧里，两圈投影都比原片宽，中点间距却短了 32.32 像素（中位数）。其中 2 帧四处均避开人物框。S06 主机另查 47 帧，R3 中点横差绝对值中位数为 0.88 → 0.87 像素。
- S06 01:31.480 的 ANKARA 可见部分 KARA 横差为 1.762 → 1.747 像素。01:39.200–01:50.760 的 Ad1 旋转段，553 个相同窗口的 0.1 秒位移差 P95 为 0.287 → 0.292 像素，均无超 1 像素窗口。S08 02:09.760 的围挡上沿偏高 1.31 → 1.36 像素。全片 47 帧支撑弱，低速窗口有 27 个超过 1 像素。
- 新登记参数沿解算站位复投全部观测，差为零。若从初始站位重新找最近点，79 行差异超过 0.01 像素，其中 16 行超过 1 像素，最大 12.93 像素。

[同一批观测](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/ice_1213/compare/paired.csv>) · [同帧双圈](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/ice_1213/compare/pair_gap.csv>) · [广告越界变化](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/ice_1213/compare/print_cost.csv>) · [复投核对](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/ice_1213/roundtrip_registered/jessica_jurka_sp/verified.csv>) · [重搜差异](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/ice_1213/roundtrip_registered/jessica_jurka_sp/restart_difference.csv>)

## 2026-12-13 旋转段稳定性工作版 1213d

当前优先使用 [camera_fit_1213d.npz](camera_fit_1213d.npz)、[参数登记](grid_fit_1213d.json) 和[复核入口](audit_fit_1213d.json)。沿用冻结的 `lane4_side_1118`，广告位置、节目范围和三组机位分配保持不变。旧版登记和原始复跑配置仍保留，读取本版时明确选择 1213d，复跑请另指定新的 `--output`。

截图是 S06 第 1,296 帧，01:48.720，PTS 1391616。01:44.580–01:44.700 及 01:48.940–01:49.000 等区间，选手进入 Ad1 二维码区域，剩余重复笔画的组位移跳到约 −20 像素。共 34 帧从原画重读，593 条旧笔画中 558 条同站位重新定位，35 条未能重新确认，另有 336 条新读数。原始峰和失败记录保留。重算全部 12 镜，3,815,918 条有效观测均进入拟合。另有 2,258 个区间的 382,598 对背景纹理用于相对运动约束。详见[公共流程](../../../../docs/PTZ_RECONSTRUCTION.md)。

在 01:39.200–01:50.760 的 579 帧原片中，按同一批 SKATING 纹理的位置比较原画运动与网格运动，单位为原片像素。每个 0.1 秒窗口覆盖连续 6 帧，要求各帧亮度相关系数都超过 0.965。窗口可以重叠，缺测不计。

| 553 个可比窗口 | 中位数 | P95 | 最大值 | 超过 1 像素 |
| --- | ---: | ---: | ---: | ---: |
| 1213c | 0.32 | 1.63 | 3.34 | 60 |
| 只重读笔画 | 0.23 | 0.71 | 2.35 | 10 |
| 1213d 另加背景相对运动 | 0.12 | 0.29 | 0.55 | 0 |

按两版相机分别重新解码、投影并复读，有 552 个共同窗口，P95 从 1.64 降至 0.30。全片 2,100 个低速背景窗口中，任一分区累计偏差超过 1 像素的从 173 个降至 27 个，S01 开场长焦仍有 25 个，S11 有 2 个。S06 入旋转时原画移动较快，01:39.220 起的手机图案仍有 2.59 像素的短时偏差。S11 末段 JU 峰值从 1.71 降至 0.80，P95 从 0.42 升至 0.51。

全片两版各自观测的残差 P95 从 4.462 降至 4.456。固定 3,815,024 条相同观测，P95 从 4.4561 变为 4.4567。回查 01:31.480 的 KARA 横差为 1.76，02:09.760 的远端上沿偏高 1.31。全部 8,672 个原片时间戳和 8,660 个同镜帧间区间已核对。公共读取器逐条重现存档站位与残差，从初值另行重搜仍有 18 条残差变化超过 1 像素。

- [原画、同精度投影和逐窗口曲线](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213d/compare/index.html>) · [旋转段三排对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213d/compare/spin.mp4>)，原片 01:39.200–01:50.760
- [全片叠加视频](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213d/review/projection.mp4>)，原片 00:34.220–03:27.640 · [全片分区复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213d/review/index.html>) · [剩余低速报警](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213d/review/motion_alerts.csv>) · [重搜差异](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213d/roundtrip_registered/jessica_jurka_sp/restart_difference.csv>)

## 2026-12-13 字组定位与全片联合重算工作版 1213c（保留对照）

保留 [camera_fit_1213c.npz](camera_fit_1213c.npz)、[参数登记](grid_fit_1213c.json) 和[复核入口](audit_fit_1213c.json)。沿用 `lane4_side_1118`，未移动广告或修改冰场。

S06 第 434 帧（01:31.480，PTS 1170944）的横向定位主要靠画面右侧，左侧 ANKARA 只剩部分字母，围挡长边对横向位移约束很弱。现在按[赛事字组定义](../../ptz_print_groups.json)读取整词或连续可见字母，在进出画、运动模糊时复核匹配，按横向覆盖分配权重。所有 3,810,360 条旧观测保留，新增 5,257 条字组实测，12 镜按三个机位联合重算。全片核对 8,672 个原片 PTS 和 8,660 个同镜帧间区间。

| 1213b 与 1213c 同帧比较 | 1213b | 1213c |
| --- | ---: | ---: |
| 截图左侧 KARA 绝对横差（像素） | 9.49 | 1.79 |
| 截图右侧 JUNIO 绝对横差（像素） | 0.06 | 1.10 |
| Ad4 ANKARA 同样可见字母的 2,136 帧，绝对横差 P95（像素） | 7.30 | 2.72 |
| 上述帧中横差超过 5 像素的帧数 | 229 | 9 |
| 全片原有观测残差 P95（像素） | 4.419 | 4.463 |
| 全片原有广告观测残差 P95（像素） | 3.082 | 3.224 |

两版分别从原画重新搜索，每帧每词至多计一次。1213c 可读的 Ad4 ANKARA 共 2,166 帧，含未配对帧共 12 帧横差超过 5 像素。S08 的 02:04.680–02:04.740 仍有局部偏差，首帧 KARA 为 8.19 像素。回查低位端机 S08 的 02:09.760，远端上沿偏高从 1.22 变为 1.27 像素。

- [18 处同帧原画及两版投影](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213c/compare/index.html>) · [同字组比较](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213c/compare/words_matched.csv>) · [同观测比较](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213c/compare/same_observations.csv>) · [低位端机复查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213c/compare/end_stats.csv>)
- [全片复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213c/review/index.html>) · [广告局部报警](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213c/review/print_alerts.csv>) · [横向覆盖](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213c/review/print_support.csv>) · [全片统计](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213c/review/summary.json>)
- [投影视频](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213c/review/projection.mp4>)，原片 00:34.220–03:27.640。

## 2026-12-13 低位端机修订工作版 1213b（保留对照）

保留 [camera_fit_1213b.npz](camera_fit_1213b.npz)、[参数登记](grid_fit_1213b.json) 和[复核入口](audit_fit_1213b.json)。固定 `lane4_side_1118`。S01、S05、S08、S10 重新联合拟合，另外八镜的安装、样条和时钟不变。保留 1213 原登记。两版的工作目录独立，复跑请显式指定新的 `--output`。

- [同帧原画及两版投影](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213b/review/comparison.html>) · [逐帧比较](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213b/review/comparison.csv>) · [同读点统计](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213b/review/identical_rows.csv>)
- [全片局部复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213b/review/index.html>) · [端机分区表](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213b/review/short_side.csv>) · [连续报警](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213b/review/short_side_alerts.csv>) · [全片统计](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213b/review/summary.json>)
- [修订版投影视频](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213b/review/projection.mp4>)，原片 00:34.220–03:27.640。截图为 02:09.760，S08 第 541 帧，PTS 1660928。另见 02:48.280，S10 第 378 帧，PTS 2153984。

按原排查锁定的 S08 124 帧与 S10 50 帧，用相同规则分别从原片复读。表中为各项均可读出的配对帧数及绝对偏差中位数，单位为原片像素。正向竖差表示投影过高。取值见[逐项统计](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213b/review/paired_stats.csv>)。

| 镜头 | 上沿 | 广告竖差 | 广告横差 | 广告左右高差 |
|---|---|---|---|---|
| S08 | 117 帧，3.78 → 0.90 | 120 帧，4.17 → 1.06 | 120 帧，3.97 → 0.35 | 120 帧，0.90 → 1.69 |
| S10 | 50 帧，3.42 → 0.87 | 50 帧，3.39 → 0.60 | 50 帧，0.63 → 0.32 | 50 帧，3.85 → 2.56 |

截图上沿偏高从 4.00 降到 1.22，广告竖差从 +4.27 降到 +1.39，横差从 −6.54 变为 −0.27。分开核查上沿与广告很重要。S08 的广告左右高差加大，S10 的 02:47.920–02:48.620 仍连续 36 帧超过 2 像素。Ad22 与 Ad25 相对各自局部上沿仍有反向差异，[三个其他节目](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213b/review/reference_controls.csv>)也有同向现象。模板、安装和局部蓝条宽度有待区分，暂保留共同几何与广告绑定。

近处冰线逐帧 P95 的中位从 9.11 降到 5.81。S08 近侧接冰线的绝对偏差中位从 0.54 增到 1.76，28 个推断交点的反投差中位从 3.04 增到 5.78 厘米，最大值从 29.51 降到 8.62 厘米。S05 长焦直接上沿在 140 个配对帧中超 2 像素的从 4 增到 24。S10 最后一个镜内区间的背景位移偏差从 5.18 升到 5.54 像素。共享标定的纵横比例和轴距修正达到先验边界。

12 镜 8,672 帧、8,660 个镜内区间均完成复投。3,791,934 条直接读数、17,194 条推算上沿、905 个整组广告定位和 327 个推断交点均以正权重进入求解。端机两版完全相同的 923,857 条直接读数 P95 从 6.12 降到 5.29。全片直接读数 P95 为 4.43，帧间背景误差 P95 为 0.74，12 个区间超过 2 像素。端机 36 段提示包括连续缺证段，不能将缺证计作通过。

由公共复核入口重新读取，3,810,360 行站位、二维偏差与残差均逐项相同。另从初始站位带分支约束重搜，90 行变化超过 0.01 像素，其中 14 行超过 1 像素。见[逐镜核对](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213b/roundtrip_registered/jessica_jurka_sp/verified.csv>)和[重搜差异](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213b/roundtrip_registered/jessica_jurka_sp/restart_difference.csv>)。两种复验方式和观测规则见[自动重建说明](../../../../docs/PTZ_RECONSTRUCTION.md)。

## 2026-12-13 自动重建工作版 1213（保留对照）

使用 [camera_fit_1213.npz](camera_fit_1213.npz) 和[参数登记](grid_fit_1213.json)。三个机位各共享一组安装与镜头参数，12 条独立连续 PTZ 样条。维持用户确认的切点。仍有局部系统偏差，尚未人工冻结。

- [原片成对局部复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213/review/index.html>) · [逐帧](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213/review/exposures.csv>) · [帧间](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213/review/intervals.csv>) · [所有连续区段](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213/review/windows.csv>) · [交点反投](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213/review/crossings.csv>) · [统计和校验值](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213/review/summary.json>)
- [全片叠加回放](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213/review/projection.mp4>) 对应原片 00:34.220–03:27.640。无声，50 fps，原时基 1/12800。逐帧解码核对 PTS 438016 至 2657792。左图保留 1920×1080，右栏为对应时刻的相机和证据。
- [重建配置](reconstruct.json) · [公共审阅入口](audit_fit_1213.json) · [复现步骤和读数定义](../../../../docs/PTZ_RECONSTRUCTION.md)

### 范围和结果

同一安装的 72 条参考镜头提供 1,167 张参考曝光。机座种子取自 Stefania 的登记。连同首尾镜的 318 帧上下文共定位 8,990 帧。只在 8,672 帧表演段交付相机。导航使用的纹理、看台和辨认机位时的传播对应不进入场地测量。首尾上下文也不计入结果。

最终 3,800,850 条直接读数和 327 个由线段推断的交点全部参与拟合，零留出。每帧至少 6 条直接读数。使用同一批最终观测比较导航初值和解算结果。下表的误差单位为 1080p 原片像素，普通边缘统计绝对法向误差，交点使用二维距离。

| 观测 | 数量 | 初值 P95 | 解算中位数 | 解算 P95 | 峰值 |
|---|---:|---:|---:|---:|---:|
| 冰面 | 1,777,866 | 7.63 | 1.46 | 5.84 | 18.05 |
| 围挡 | 950,674 | 2.73 | 1.05 | 2.90 | 15.72 |
| 广告 | 1,072,310 | 4.99 | 0.77 | 3.15 | 31.34 |
| 直接读数合计 | 3,800,850 | 6.49 | 1.10 | 4.64 | 31.34 |
| 推断交点 | 327 | 14.71 | 3.15 | 8.90 | 19.87 |

全片各行合计，RMS 从 2.94 降到 2.33，P99 从 10.23 降到 8.83。单点最大值从 25.60 增至 31.34。仍有 26,033 条超过 10 像素。按每条路径连续至少 6 帧的中位误差统计，190 段持续达到 6 像素，覆盖 2,450 个不重复帧。按同一初值对照，278 段明显改善，20 段退化。多个信号可以重叠。

| 镜头 | 初值 P95 | 解算 P95 | 弱约束帧 | 无冰面读数帧 |
|---|---:|---:|---:|---:|
| S01 | 5.57 | 4.50 | 31 | 111 |
| S02 | 5.47 | 4.46 | 55 | 0 |
| S03 | 6.01 | 4.21 | 0 | 31 |
| S04 | 4.29 | 3.23 | 0 | 0 |
| S05 | 7.59 | 5.92 | 0 | 0 |
| S06 | 4.07 | 3.26 | 0 | 0 |
| S07 | 8.39 | 5.80 | 0 | 0 |
| S08 | 7.33 | 6.01 | 0 | 0 |
| S09 | 4.83 | 3.89 | 0 | 0 |
| S10 | 8.88 | 6.27 | 0 | 0 |
| S11 | 7.30 | 5.09 | 6 | 0 |
| S12 | 13.75 | 1.40 | 0 | 157 |

8,660 个镜内区间全部检查了相邻帧与样条中点，范围内共 1,361,682 对背景匹配。区间位移误差中位数的 P95 为 0.75 像素，12 个区间超过 2 像素。最差为 S02 的 00:59.740–00:59.760，88 对匹配，中位偏差 6.05 像素。该区间中点相对两端线性平均的模型差为 9.55 像素。保留原始 PTS，无补帧或重定时。

公共审阅入口从登记包重新投影。3,801,177 行的解算站位、二维差向量和残差逐项重现，未知材料与投影失败均为 0。额外从读点初始站位重新搜索一次，99 行有符号误差变化超过 0.01 像素，其中 14 行超过 1 像素。主要集中在圆弧，见[重搜差异](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/fit_1213/roundtrip_registered/jessica_jurka_sp/restart_difference.csv>)。

### 真实画面复核和使用限制

1. S11 的 03:13.900 可见 JUNIOR。整组字形复读后，N 的 12 条轮廓读数中位误差约 1.38 像素。S02 的 00:51.020 与 S11 的 03:03.240，按轮廓包含关系修正 O 的内部空白后，TOTO 相邻字母错配得到纠正。S05 的 01:19.860 与 S08 的 02:03.880，ANKARA 仍有明显横向模糊与偏移。
2. S09 的 02:14.680–02:17.300 在 lane4:edge2 上连续 132 帧偏差，段中位 8.87 像素。另一条线 lane3:edge2 与中线 C 在 02:14.780–02:14.920 的 4 个推断交点，反投差达 42.56–45.72 厘米。原画上宽红带穿过浅色横纹，线段在交界处偏移。S08 的 02:08.260 另有一个 29.51 厘米的交点。327 个交点反投差的中位数 3.37 厘米，P95 为 8.46 厘米。用于运动员落点时尤其要避开把这些远端交点当精确尺度的做法。
3. S10 的 02:58.100–02:59.060，lane4:edge2 段中位从 0.9 升至 4.8 像素。02:59.380 画面左缘只剩局部广告笔画，Ad5 的 31.34 像素是全片单点峰值。S12 只能靠围挡与广告，03:24.860 的帧间检查只剩 10 对背景匹配。
4. 原片中有 10 帧缺少人物检测框，采用邻帧扩张遮挡，保留缺失记录。Ad13 复用赛事审阅配置中已登记的 assets_r4 素材替代，见参数登记中的 geometry_assets。实际对照了 1118 与 1210 的路径，68 条冰面和 2 条围挡路径均一致。1210 改动了 160 条同名广告路径，停用 14 条并新增 101 条。没有切换本节目场地或其他节目的绑定。

单节目原片  [zuWPGOOfwMg.mp4](<D:/CodexData/RinkSpace_Data/events/ankara_2026/media/originals/zuWPGOOfwMg.mp4>)

全场原片  [oxXu1avhrvs.mp4](<D:/CodexData/RinkSpace_Data/events/ankara_2026/media/originals/oxXu1avhrvs.mp4>)

逐帧对应  [frame_correspondence.csv](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/intake_1204/frame_correspondence.csv>)
