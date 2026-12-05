# Stefania Gladki 安卡拉短节目 · 第 98 轮相机配准与回放

[完整有声回放（PotPlayer）](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review98/stefania_gladki_ankara_grid_1080p50.mp4) · [九镜头同帧对照](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/finalqa/joint98r/nine_shots.jpg) · [相机参数](camera_joint98_1201.npz) · [原片、相机、取点与回放登记](grid_joint98_1201.json)

S02–S10 共 8,666 个原片显示帧，源时间 00:32.440–03:25.740。回放从原片 00:32.440 开始。以下时间均为原片时间。在 PotPlayer 的回放时间上定位，减去 32.440 秒即可。场地沿用冻结的 `lane4_side_1118`，本轮调整了取点及三台相机的联合估计。下文像素均为原片 1920×1080 像素。横纵偏差取模型减原片，向右和向下为正。对线和环缘使用垂直于漆边的距离。

## 用户标出的曝光

| 镜头与原片时间 | 第 95 轮与第 98 轮的同帧结果 |
|---|---|
| S02 · 00:34.400 | 开场仍稳定。Ad1、Ad2 的长直笔边倾角偏差中位数分别为 0.49° → 0.49°、1.70° → 1.71°。笔边位置 P95 为 6.10 → 6.11、1.58 → 1.58 px。开场歪字仍可见。 |
| S03 · 00:38.480–00:38.920 | 按原片透印边缘分开读 Ad5 的“4”和“0”。38.480 秒的偏差中位数为 1.05、0.86 px，38.880 秒为 1.01、1.12 px。38.480 秒仍是本轮全片同景三帧检查的最大值 2.36 px/帧²。 |
| S03 · 00:45.540 | Ad12 盾牌左上角从右 8.12、下 2.70，变为左 1.13、上 0.23 px。单独复核的右上角与下方 B 的横向偏差分别为左 0.70 和 1.35 px。 |
| S03 · 00:55.680 | Ad3 左边缘的法向偏差从 13.17 降到 5.16 px，仍偏左。Ad5 两条色边和 Ad6、Ad7 可读横边的绝对偏差均在 0.29–0.99 px。右侧 B2 补到 8 个双边中点，P95 为 0.89 → 1.27 px。 |
| S04 · 00:57.880 | 前景 R1 的内、中、外环共读出 81 点，回放实际显示 66 点，12 点进入最终原生曲线目标。另留的 43 点 P95 为 10.98 → 5.94 px。邻近 R2 在这一帧的 102 个合格新读点上退步，绝对法向偏差 P95 从 4.65 升到 8.19 px。 |
| S04 · 01:06.120 | Ad2 的 SKATING 中 I、N 横向偏差从右 7.87、8.58 降至右 3.64、4.24 px。纸板左上、右上、右下角分别还偏右 5.14、0.67、0.31 px。此前单独对纸和字求解，会把 66.48–66.56 秒的 lane 3 右封口拉偏，最终用两个深度的实物共同约束。 |
| S06 · 01:52.800、01:53.940 | Ad25、Ad24 徽记轮廓从偏右 9.23、4.61 变为右 2.31、左 1.86 px，原片不同水平切片的离散约 3.4 px。随后 Ad23 的 TOTO 红字从右 7.17 降到右 6.25 px，上方红弧从左 0.97 到左 2.14 px。分别复读两块颜料，二者仍存在方向相反的残差。 |
| S07 · 02:08.240、02:09.560 | 低位左底线另取的 23 个中点，P95 从 13.98 降到 9.65 px。F1 中圈新读 14 点，中位数从 8.97 降到 4.63 px，法向 P95 从 10.94 到 10.91 px。尖端中央的原片拖影太重，同一漆边尚不能可靠定位。 |
| S07 · 02:15.540 | Ad4 的 ANKARA，K 角点从左 6.27、下 3.15 变为左 0.53、下 0.22 px，R 角点从左 5.57、下 3.66 变为左 0.03、下 0.75 px。Ad3 三个纸角的横向偏差为 −1.98 至 +1.12 px。 |
| S08 · 02:27.660 | 远侧蓝带以蓝色与背景交界的上沿取点。六处同列可对照的旧点向上纠正 3.42–6.63 px。回放显示 8 个新远缘读点及 66 个近挡板读点。三个位于空间留出区的远缘点 P95 从 2.24 降到 1.62 px。 |
| S09 · 02:57.020 | Ad1 上排 ALL 两个 L 的上缘绝对法向偏差降至 0.05、0.19 px。下排 ONE APP 的第一个 P 从左 8.03、下 5.81 变为左 1.41、下 2.15 px。纸板右下角仍偏右 2.88、偏上 3.27 px。 |
| S10 · 03:10.360、03:17.080 | 近景大蓝圈 C0 在 974 帧中的 967 帧可读，两处留出中点 P95 分别为 3.48 → 2.07、4.14 → 1.83 px。远处 F3 是另一条压扁的小弧，缺少足以确认各层的可见漆边。 |

[广告字边和纸角逐点复测](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/ad/score_joint98r.json) · [S06 徽记与 TOTO 色带复读](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/finalqa/joint98r/silhouette/comparison.json) · [分冰线、分圈与围挡的留出点](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/finalqa/joint98r/held_source_scores.json) · [Ad5 数字实物测量](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/ad5check/physical/joint98r.json) · [低位端部训练与复核](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/end97/checks.json)

旧 F1 左尖的六个亮度点离本轮投影的曲线距离 P95 为 22.25 px。逐点复看准确曝光及前后 40 毫秒，六条灰白亮度过渡的 20%–80% 宽度为 23.5–33.3 px，色差无法把这些点定位在同一颜料边界。新取的 14 点位于尖端上、下方可分辨的弧段。尖端中央保留缺测。[原片、历史点与两版投影](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/finalqa/joint98r/f1_left_tip/source_and_projection.jpg) · [六条原片颜色与亮度剖面](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/finalqa/joint98r/f1_left_tip/horizontal_source_profiles.jpg)

## 靶圈、快摇与每条 lane 的右端线

逐帧复查 S04 的 608 帧，能辨认至少一只 R1–R4 的有 371 帧。第 95 轮在其中 142 帧显示过同一可见圈上的点。本轮在 357 帧取得新的原片读数，最终回放中 337 帧显示该圈的合格读点，284 帧有实际拟合点。有些源帧落在保留或缓冲区。单看 R1，可见的 71 帧中，回放覆盖从 5 增至 53，拟合覆盖从 2 增至 52。最贴画沿的一些扁弧仍无法区分环层。[S04 逐帧可见性](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/ice/coverage_s04.json) · [S04 原片、旧回放和本轮回放](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/finalqa/joint98r/s04.jpg)

快摇段用实测的场景运动和原片颜色过渡宽度复查远景广告。5,111 条旧拟合行和 32,816 条旧显示行因局部颜料台阶消失或过宽而撤出。S03 55.580–55.700 秒右侧 B2 在 7 帧读得 44 个漆线中点。用于校正的前 7 个读数单列开发，其余 37 点上 P95 为 0.71 → 0.91 px。S08 经原片遮挡复核的 497 个快摇检查点 P95 从 9.99 降到 8.04 px。S06 01:53.860 的 CAN 仍约 11 px。[快摇广告读数](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/blur/verified.json) · [S08 近景遮挡与 S07 冰面纹理](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/local_joint98r.json)

下表比较各条 lane 右端短线 `ice.laneN:edge1`。数字是同一组时间留出中点到该短线的 P95。

| 机位 | lane 1 | lane 2，第 95 → 98 轮 | lane 3，第 95 → 98 轮 | lane 4，第 95 → 98 轮 |
|---|---|---:|---:|---:|
| S04 长边副 | 画外 | 10.69 → 10.06 | 9.79 → 9.65 | 8.71 → 8.31 |
| S06 长边副 | 画外 | 两侧漆边无法分辨 | 6.71 → 6.41 | 2.67 → 2.71 |
| S09 长边副 | 画外 | 9.10 → 8.43 | 8.81 → 8.50 | 7.43 → 7.34 |

S04 的 lane 3 在空间留出上仍为 7.45 → 7.95 px。另试的两组单独封口修正，有的改善 lane 3 却拉偏长边、广告或 lane 4。S06、S09 采用九镜头联合结果。S07 左底线的 49 个原时间检查点为 11.91 → 6.76 px，76 个另留站位为 5.30 → 5.15 px。其中部分相邻曝光本次进入开发，详见分组。重新绑定的冰面纹理在空间留出位置 P95 为 9.61 → 12.54 px。[逐条封口与底线原片](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/source_joint98r.json) · [两组额外试算及深度偏差](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/lane97/README.md)

远侧蓝色上沿共核对九镜头 8,666 帧。8,075 帧有可验证的上缘，305 帧在画外或背向相机，286 帧遮挡或原片边缘未分辨。保留 93,408 个合格读点。按同一原片位置审查，56,877 个旧拟合点和 266,989 个旧显示点被替换或撤下，其中包括无法确认所取蓝带边界的点。S08 的 1,452 个时间检查和 781 个空间检查读点，P95 分别为 4.02 → 3.03、4.39 → 3.62 px。[九镜头蓝带取点及排除记录](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/rail/inventory.json) · [蓝带同点复算](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/rail/same_raw_joint98r.json)

## 网格跳动与相机物理检查

在每个硬切内用原片静止纹理跟踪三个连续曝光，比对画面运动的二阶差分。每个检查位置至少有三个分散的空间单元。8,648 个可能的三帧组中，8,630 个有足够原片证据。全片逐组三帧误差 P95 为 0.724 → 0.704 px/帧²，最大值为 6.64 → 2.36。S02 的 252 组全部可查，P95 为 0.27，最大为 0.52。另用重新跟踪且留出的纹理块核对，S06 在 01:51.580 的回摆为 8.47 → 0.99，S07 在 02:06.940 为 9.64 → 1.17。S09 在 02:53.960 的一组则为 0.83 → 1.91。S03 有 3 组、S08 有 15 组缺乏足够画面证据。[全片每组三帧读数](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/trajectory/joint98r/audit.json) · [局部独立纹理跟踪](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/motion/joint98r.json)

三台相机的机械支点在各自镜头间固定，均在围挡外。按曝光中心、传感器上下行及相邻曝光中点检查了 34,655 个时刻，旋转矩阵有效，焦距为正，全画幅畸变映射通过单调性检查。最快横摇在 S08 原片 02:28.120，为 98.15°/秒。该帧七个静止纹理单元给出 56.61 像素/帧的原片位移，模型为 55.91。该镜头的最大对数焦距变化率为 2.12/秒，出现在 02:48.860，原片和模型分别为 60.01 与 59.58 像素/帧。[分轴速度、加速度与同帧纹理](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/finalqa/joint98r/physical_events.json) · [物理支点、旋转与传感器全域](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/joint98r_installation.json)

低位相机仍有机械解释上的不确定性。S07 原片 02:22.360–02:25.480 的 157 帧，模型入瞳的水平投影位于围挡轮廓内，最深 0.00130 个场长，全段入瞳均高于板顶。固定支点在围挡外 0.00376 个场长。S02 长焦端推算的轴向杆臂为 −0.0121 至 −0.0106 个场长。现场照片支持固定支架的位置类型，未量出支点坐标、变焦入瞳行程和云台速度上限。尝试更紧凑的安装后，S07 底线的保留误差反而扩大。现有影像支持快摇本身，尚不足以确认这组杆臂就是实物尺寸。[实物照片、杆臂与两种替代安装试算](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/opening/mount_rebase96.json) · [开场字边与跨机位检查](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/opening/cross_view_stems96.json)

## 九镜头同点对照与交付

成片为 H.264 和 AAC，50 fps。1920×1080 原片区域保留原尺寸，含顶部原片时码与右侧俯视图的审阅画布为 2560×1144。逐帧解码的 8,666 个时刻全部与原片 PTS 对应，每帧均有可见网格和原片读点。音轨取自同一原片样本区间，长 02:53.320，九个音频窗的最低相关系数为 0.999886。[逐帧覆盖](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review98/coverage.csv) · [编码、音轨与原片时钟校验](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review98/review.json)

| 镜头 | 原片首末显示帧 | 帧数 | 117,995 个历史检查点按镜头的 P95，第 95 → 98 轮 |
|---|---|---:|---:|
| S02 | 00:32.440–00:37.500 | 254 | 6.51 → 6.41 |
| S03 | 00:37.520–00:55.700 | 910 | 4.81 → 6.31 |
| S04 | 00:55.720–01:07.860 | 608 | 5.92 → 6.13 |
| S05 | 01:07.880–01:48.120 | 2,013 | 3.37 → 3.48 |
| S06 | 01:48.140–01:54.120 | 300 | 6.99 → 7.31 |
| S07 | 01:54.140–02:25.660 | 1,577 | 6.82 → 7.27 |
| S08 | 02:25.680–02:48.860 | 1,160 | 5.01 → 5.27 |
| S09 | 02:48.880–03:06.260 | 870 | 6.34 → 6.40 |
| S10 | 03:06.280–03:25.740 | 974 | 3.70 → 4.66 |

最终有声文件另取 23 个原片曝光做 35 处同帧裁切，对照原片、第 95 轮和第 98 轮。第 98 轮对应曝光的 7,585 个台账红点均在编码图像的原片位置复现。S03 的 B2 为 0 → 8 点，S04 的 R1 为 0 → 66 点，S08 明确识别为蓝带上沿的点为 0 → 8 点。九镜头有冰面实测点的帧增加 96 帧，撤去模糊轮廓后有广告实测点的帧减少 63 帧。[逐曝光编码红点与裁切记录](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/finalqa/joint98r/matched_playback.json)

历史同点整体 P95 从 5.46 升到 5.84 px，分层为冰面 5.87 → 6.04、围挡 5.04 → 5.45、广告 5.84 → 6.16 px。这个集合保留了历史材料口径。用户指定的实物笔边、颜色层和漏取点另外在两轮的同一原片曝光上复核。本版登记为审阅候选，默认相机仍沿用原登记。[历史同点逐镜头结果](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/legacy98r/comparison.json)

最终原生求解使用 326,107 个实物曲线点、175,575 组实测运动、44,730 组三曝光运动、1,538 组原片定位、926 组同曝光实物笔边差分，以及 43,330 组单列的轨迹参考投影。已去掉旧 Ad2 K 的 24 组跨斜臂差分，加入 132 组可辨的 T/N 同边读数。64.720 秒有一条外环原始亚像素读数落在画幅左侧，最终求解和显示均剔除。控制器接受 23 次更新后停止，未取得数值收敛证明。训练选点、历史试算及失配保留在登记中。已知截图用作片内诊断，直接用于本轮调整的原留出读数已重新标为开发。[实际求解及目标项](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/joint98r/fit.json) · [最终主日志](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/joint98r/solve.jsonl) · [原片传感器越界读数](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/joint98r/original_sensor_exclusions.json)
