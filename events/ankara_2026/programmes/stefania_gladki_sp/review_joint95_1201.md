# Stefania Gladki 安卡拉短节目 · 第 95 轮

第 95 轮覆盖 S02–S10 的 8,666 个原片显示帧，源时间 00:32.440–03:25.740。Ad5 左侧“40”在拉远时的假回摆明显减小。低位端部的红色左底线、长边副机位中每条可辨 lane 的右端封口也更贴近原片。底线接近画面下沿时仍有偏差。安卡拉场地使用已冻结的 404 个数值和 922 条三维路径。第 95 轮登记为审阅候选。[完整回放（PotPlayer）](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review95/stefania_gladki_ankara_grid_1080p50.mp4) · [九镜头相机](camera_joint95_1201.npz) · [原片、冻结场地与逐帧记录](grid_joint95_1201.json)

## S03 · Ad5 左侧的“40”

截图的原片时间是 00:38.480，对应回放 00:06.040。00:38.880 的回摆最明显。原片上“4”斜笔左尖位于 (237.04, 196.37)，第 90 轮投在原片左上方，横向差约 10 像素。第 95 轮沿用原片字边的明暗极性，在两个边的交点复查位置。下表为 1920×1080 原片上的二维位置误差中位数。“4”取两个拐角，“0”最多取六个可见拐角。00:38.480 有两个拐角被比分牌遮挡。[六帧原片地标图](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/ad5check/physical/source_landmarks.png) · [第 95 轮同点投影](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/ad5check/physical/joint95.json)

| 原片 | 回放 | “4” 第 90 → 95 轮（像素） | “0” 第 90 → 95 轮（像素） |
|---|---|---:|---:|
| 00:38.480 | 00:06.040 | 2.84 → 1.06 | 1.36 → 0.86 |
| 00:38.760 | 00:06.320 | 7.45 → 0.89 | 6.53 → 0.97 |
| 00:38.860 | 00:06.420 | 9.66 → 0.79 | 8.49 → 0.82 |
| 00:38.880 | 00:06.440 | 10.44 → 1.01 | 9.55 → 1.13 |
| 00:38.900 | 00:06.460 | 7.09 → 0.84 | 6.64 → 1.20 |
| 00:38.920 | 00:06.480 | 6.16 → 0.91 | 5.05 → 0.78 |

蓝色色条、左部和中部日文提供了求解用的原片运动读数。“40”的纹理另用双向光流测量。以 00:38.880 为中心，连续三帧的回摆误差从“4”的 3.74 和“0”的 3.84 降到 0.33 和 0.30 像素。00:38.300–00:39.080 整个起拉窗的 P95 分别为 2.10 → 0.57、2.02 → 0.68。00:41.120–00:41.160 的真实快速移动得到保留，原片每帧位移约 37.0–37.9 像素，模型为 36.9–37.5。另在 00:38.480–00:38.900 的三个保留内孔上复核 377 个轮廓读数，P95 为 8.06 → 1.90 像素。[独立光流逐帧读数](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/ad5check/joint95.json) · [保留轮廓与色条角点](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/source_joint95.json)

早期的静态扫描在 00:38.860、00:38.880 报出约 14 像素的尾差。按原片复读，“4”三角孔的一组扫描跨到了斜笔外边，两条实物边的亮度极性相反。原始读数和复查保留在案。字右侧渐变横笔的轮廓还有约数像素的宽度差，比分牌覆盖的笔画保持缺测。[极性与错配复查](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/ad5check/physical/README.md) · [原片和两版成片同帧对照](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review95/ad5_40.jpg)

## S07 · 低位端部的红色左底线

可读区间位于原片 02:05.120–02:08.460。S02 的 254 帧全程看不到这条底线。S07 两端与围挡的接点也在画外。取点时从红漆两侧读中心，另用邻近 F1、F2 靶圈区域的原片纹理约束相机运动。重新检查画面下沿后，在 02:08.440、02:08.460 找到五个可训练的新中点。它们位于原先保留的时间窗之后，也避开了单独保留的底线区段。[原片可见范围](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/low/coverage_s07.json) · [新增下沿读数与取点时刻](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/v95/exit_registration.json)

| 原片检查 | 第 90 → 95 轮（像素） |
|---|---:|
| 19 个保留时刻、49 个底线中点的 P95 | 17.86 → 11.91 |
| 沿底线另留出的 76 个中点的 P95 | 9.89 → 5.30 |
| 02:08.240，原有 11 个双边中点的 P95 | 18.21 → 12.02 |
| 02:08.240，另一次下沿扫描 23 个中点的 P95 | 20.96 → 13.98 |
| 02:05.780 / 02:05.800，底线与 lane 的两个二维实物交点 | 16.13 → 14.71 / 14.58 → 13.08 |

02:08.240 对应回放 01:35.800，左下方仍可看到模型与红漆的间隙。两次原片扫描覆盖的横向范围不同。另保留的冰面纹理以原片参考曝光重新绑定冰面，在 157 个空间保留位置上的跨帧位移误差 P95 从 6.53 升到 9.61 像素。S07 全镜头的历史同点 P95 为 6.87 → 6.82。[分时段和分区复算](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/source_joint95.json) · [实物交点、出画红线与冰面运动](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/local_joint95.json) · [同帧对照](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review95/left_goal.jpg)

## S04、S06、S09 · 每条 lane 的右端封口线

“右端线”是连接同一条 lane 两条长边的短线，冻结标签为 `ice.laneN:edge1`。逐帧检查了三个长边副机位镜头的全部 1,778 帧。第 90 轮在这三个镜头的右端封口上没有实际拟合点。此次取得 2,446 个训练用灰漆双边中点，另留 818 个时间检查点、450 个空间检查点。下表为时间检查点到各自封口线的垂直距离 P95，单位为原片像素。[逐条身份、区段和缺测](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/side/review.md) · [所有右端封口读数](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/side/right_closures.json)

| 同一 lane 的右封口 | S04 第 90 → 95 轮 | S06 第 90 → 95 轮 | S09 第 90 → 95 轮 |
|---|---:|---:|---:|
| lane 1 | 画外 | 画外 | 画外 |
| lane 2 | 28.94 → 10.69 | 仅见边缘，两侧漆边未分辨 | 31.15 → 9.10 |
| lane 3 | 25.65 → 9.79 | 20.64 → 6.71 | 27.15 → 8.81 |
| lane 4 | 14.38 → 8.71 | 7.95 → 2.67 | 11.19 → 7.43 |

可到 S04 原片 00:59.900 看 lane 2，01:06.520 看 lane 3。S06 原片 01:49.500 看 lane 3。S09 原片 03:00.780 可同时看 lane 3 和 4。按空间保留的 lane 3 也从 26.54、29.08、28.17 降到 7.45、7.21、8.50。lane 4 的空间保留点在 S04 和 S09 有所退步，分别为 5.54 → 8.71 和 6.57 → 7.53。图中画外的拐角不计作实测。[S04、S06 同帧对照](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review95/right_lane_a.jpg) · [S09 两条不同的右端封口](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review95/right_lane_b.jpg)

## 九镜头源时间、开场与其余偏差

下表在同一批 117,995 个历史检查点上比较两轮参数。每行的 P95 涵盖该镜头原有的冰面、围挡和广告点。合并 P95 为 5.315 → 5.459 像素，其中冰面 5.842 → 5.869、围挡 4.978 → 5.036、广告 5.305 → 5.839。全部材料来自本节目，部分时段用于选择候选。用户的完整回放验收仍待进行。[逐镜头同点复算](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/legacy95/comparison.json) · [九镜头成片缩览](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review95/nine_shots.jpg)

| 镜头 | 机位 | 原片首末显示帧 | 回放起点 | 帧数 | 历史 P95，90 → 95 |
|---|---|---|---|---:|---:|
| S02 | 低位端部 | 00:32.440–00:37.500 | 00:00.000 | 254 | 6.55 → 6.51 |
| S03 | 长边主 | 00:37.520–00:55.700 | 00:05.080 | 910 | 5.04 → 4.81 |
| S04 | 长边副 | 00:55.720–01:07.860 | 00:23.280 | 608 | 5.09 → 5.92 |
| S05 | 长边主 | 01:07.880–01:48.120 | 00:35.440 | 2,013 | 3.37 → 3.37 |
| S06 | 长边副 | 01:48.140–01:54.120 | 01:15.700 | 300 | 5.57 → 6.99 |
| S07 | 低位端部 | 01:54.140–02:25.660 | 01:21.700 | 1,577 | 6.87 → 6.82 |
| S08 | 长边主 | 02:25.680–02:48.860 | 01:53.240 | 1,160 | 4.86 → 5.01 |
| S09 | 长边副 | 02:48.880–03:06.260 | 02:16.440 | 870 | 5.47 → 6.34 |
| S10 | 长边主 | 03:06.280–03:25.740 | 02:33.840 | 974 | 3.60 → 3.70 |

- **S02 开场。** 原片 00:34.400，Ad2 竖笔倾角偏差中位数从 1.84° 降到 1.70°，Ad1 约 0.49°。同帧笔边位置 P95 分别为 1.42 → 1.58、5.87 → 6.10 像素。开场保留印刷点的相邻帧位移误差 P95 为 0.238 → 0.239。第 95 轮相对用户确认稳定的第 86 轮，S02 三个云台通道的差值全程各为常量。[原片字边](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/stems/joint95/scores.json) · [逐帧运动](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/s02_stationary83/s02_stationary83_joint95.json)
- **靶圈。** S04、S06、S09 分别有 128、48、315 帧取得靶圈实测。按时间保留的颜色边界 P95 分别为 4.52 → 4.50、1.93 → 3.10、5.67 → 4.84 像素。S07 原片 02:09.560 的 F1 中环左缘仍有约 20 像素偏差。环缘与各 lane 实物分别核对。[分圈、分扇区与覆盖](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/rings95.json) · [S07 近冰线及 F1 复查](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/direct_joint95.json)
- **S08 快速移动。** 原片复核确认 29 个旧 B1 读点落在近侧围挡或缆线上，其中 10 个曾实际用于第 90 轮拟合。第 95 轮撤下这些读点。在两轮相机上对保留的同一批 497 个快摇检查点复算，P95 为 9.69 → 9.99 像素。S06 原片 01:53.860 的远景 CAN 区也仍有约 11 像素偏差。[原片遮挡与旧行身份](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/near/s08_occlusion91.json) · [统一剔除后的两轮结果](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material91/local_joint95.json)
- **S10 尾镜。** 最后 974 帧均纳入。7,317 个时间检查冰线点 P95 为 3.84 → 3.85 像素，3,156 个空间检查点为 6.72 → 6.86。F3 仅有六个跨时间外环检查点。原片 03:10.360 可看该圈，03:17.080 可看近冰线。[S10 原片冰线、靶圈与纸角](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/s10/evidence_joint95.json)

第 95 轮纳入 354,888 个实物曲线点、173,238 组实测运动、1,485 组原片定位和 818 组同帧笔画差分。另有 43,330 组轨迹参考投影。818 组同帧差分从原片端点和原生投影独立重算，与求解器记录最大相差 0.00000005 像素。三套安装在各自镜头间共享，已检查的传感器时刻均通过全画幅畸变检查。第 95 轮接受 21 次更新后由控制器停止，尚无数值收敛证明。[第 95 轮主日志](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/joint95/solve.jsonl) · [三套安装与全画幅检查](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/joint95_installation.json) · [各轮参数与原片证据](grid_joint95_1201.json)

最终有声 MP4 按 1/12800 秒时间基逐帧解码，8,666 帧与原片 PTS 一一对应。每个显示帧均有可见网格和原片读点。回放长 02:53.320，最后一帧起于 02:53.300。九处两秒音频窗的最低相关系数为 0.999886。在最终有声回放上按同一源时间检查了九镜头、17 处原片裁切。[逐帧覆盖](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review95/coverage.csv) · [音画校验](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review95/review.json) · [原片裁切时间](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review95/source_crops.json)
