# Stefania Gladki 安卡拉短节目 · 第 90 轮

第 90 轮在冻结安卡拉冰场上联合拟合了 S02–S10。原片从 00:32.440 到 03:25.740，共 8,666 帧。开场两块广告的字边位置更贴近原片，左侧 Ad2 的竖笔仍歪，右侧 Ad1 的字距仍偏宽。低位端部 S07 的近侧冰线和长边主机位 S08 的近侧灰线也有改善。本版登记为九镜头审阅候选。[完整回放（PotPlayer）](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review90/stefania_gladki_ankara_grid_1080p50.mp4) · [相机参数](camera_joint90_1201.npz) · [逐帧证据、参数与校验值](grid_joint90_1201.json)

## S02 开场的字和网格

原片 00:34.400 对应回放 00:01.960。左侧为 Ad2 的「…KATING.COM」，右侧为 Ad1 的「ALL SKATING / ONE APP.」。在同一原片的九个时刻，按绿色和红色通道实测可辨笔画，再将冻结字形投到这些位置。下表为 00:34.400 的结果。位置数字是各笔画中部横向或纵向误差的 P95，倾角数字是可辨长直边角差绝对值的中位数，均在 1920×1080 原片上计算。[左侧放大](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/stems/joint90/440320_Ad2.png) · [右侧放大](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/stems/joint90/440320_Ad1.png) · [原片与两版实际回放对照](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review90/opening_letters.png)

| 实物 | 第 86 → 90 轮位置误差 | 第 86 → 90 轮倾角偏差 | 仍可看到的偏差 |
|---|---:|---:|---|
| 左侧 Ad2 | 4.50 → 1.42 像素 | 1.95° → 1.84° | T 左边的原片角度为 +0.70°，模型为 −0.70°。T 和 I 的上下两端仍有错位。 |
| 右侧 Ad1 | 9.82 → 5.87 像素 | 0.49° → 0.49° | 上排末个 L 到 N 的原片间距为 254.66 像素，模型为 261.84。下排 E 到末个 P 仍宽 5.03 像素。 |

两块广告在九个检查时刻的字边位置 P95 均比第 86 轮低。不同词的变化有别，按整词的保留轮廓统计，Ad2 的 SKATING 从 6.58 降到 2.89 像素，COM 从 3.18 升到 4.39，Ad1 的 SKATING 从 10.06 降到 5.78，ONE 从 4.45 升到 6.83。相机求解使用 7,805 个新增字边点和 651 组同帧笔画或字距差分。近处原片的 83,956 个合格读点包含同一笔画在相邻曝光的重复观测。[分字、分时刻的实测](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/stems/joint90/scores.json) · [逐词复算](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/source_joint90.json)

第 86 轮的开场稳定性已获用户确认。第 90 轮给整段 S02 的摇摄、俯仰和变焦控制点各加同一个常量，复核了真实相邻帧位移。印刷图案留出的相邻帧残差 P95 为 0.231 → 0.238 像素，二阶差分为 0.378 → 0.376。冰线独立读数分别为 0.450 → 0.456、0.593 → 0.590。00:34.400 的两个纸角改善，黄踢脚板 P95 从 7.24 升到 8.41 像素。[开场逐帧位移](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/s02_stationary83/s02_stationary83_joint90.json) · [冰线位移](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/s02_stationary83/s02_stationary83_ice_joint90.json)

定下候选后，又在六个其他镜头按原片复读同一批字。Ad2 的 T 在 S06 原片 01:51.120 的左右笔边角差为 +1.66°、+2.42°，在同一长边副机位的 S09 02:59.780 为 −0.25°、+0.37°。S07 快摇中的远景字有清楚的横向拖影，两个笔边均未取得合格读数。几处 Ad1 的 L 同样受拖影、遮挡或有效笔段短的限制。这批证据仍不足以把剩余误差唯一归给相机或印刷模板。[跨镜头原片裁切](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/cross_view_stems90.jpg) · [有读数和缺测的全部分支](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/cross_view_stems90.json)

## 逐镜头源时间与误差

回放第一帧为 00:00.000。历史列在同一批旧留出点上比较第 82、90 轮。直冰线列在第 86 轮另取的原片双边点上比较第 86、90 轮，S06、S08 均已按复核后的实物身份修正。S10 使用本轮按时间保留的 7,317 个冰线读点，单列第 82、90 轮。[历史同点](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/legacy90/comparison.json) · [直线按镜头明细](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/source_joint90.json) · [S10 明细](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/s10/evidence_joint90.json)

| 镜头 | 机位 | 原片首末显示帧 | 回放起点 | 帧数 | 历史 P95，82 → 90 | 直冰线 P95，像素 |
|---|---|---|---|---:|---:|---:|
| S02 | 低位端部 | 00:32.440–00:37.500 | 00:00.000 | 254 | 8.08 → 6.55 | 9.09 → 9.74 |
| S03 | 长边主 | 00:37.520–00:55.700 | 00:05.080 | 910 | 4.67 → 5.04 | 6.83 → 6.59 |
| S04 | 长边副 | 00:55.720–01:07.860 | 00:23.280 | 608 | 5.08 → 5.09 | 10.47 → 10.59 |
| S05 | 长边主 | 01:07.880–01:48.120 | 00:35.440 | 2,013 | 3.36 → 3.37 | 4.34 → 4.35 |
| S06 | 长边副 | 01:48.140–01:54.120 | 01:15.700 | 300 | 6.04 → 5.57 | 3.27 → 3.27 |
| S07 | 低位端部 | 01:54.140–02:25.660 | 01:21.700 | 1,577 | 7.10 → 6.87 | 8.40 → 7.23 |
| S08 | 长边主 | 02:25.680–02:48.860 | 01:53.240 | 1,160 | 4.30 → 4.86 | 7.85 → 7.80 |
| S09 | 长边副 | 02:48.880–03:06.260 | 02:16.440 | 870 | 5.32 → 5.47 | 9.37 → 9.22 |
| S10 | 长边主 | 03:06.280–03:25.740 | 02:33.840 | 974 | 3.50 → 3.60 | 3.88 → 3.84（82 → 90） |

九镜头的 117,995 个历史点合并 P95 从 5.334 降到 5.315 像素。冰面由 5.573 升至 5.842，围挡由 5.034 降至 4.978，广告由 5.529 降至 5.305。这批点和后列的专项读数覆盖不同材料。本节目内的部分保留点参与了各轮候选选择。[分材料和分镜头数据](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/legacy90/comparison.json)

## 冰线、靶圈与快速移动

- **S06 原片 01:48.140–01:49.320。** 第 86 轮报告把 R4 外环下沿的 22 个点认作 lane4，得出了约 19 像素的偏差。沿邻帧可见环带横移、转弯，真正的 lane4 在它下方延续。新选的 130 个双边中点覆盖六帧，另留三帧九点，后者的 P95 从 0.57 降至 0.40 像素。01:49.320 本帧 lane4 的两侧仍无法可靠辨认。01:53.860 远景 CAN 字区在原片拖影，残差约 11.25 像素。[误配原行和邻帧图](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/lane/review.md)
- **长边副机位靶圈。** S04、S06、S09 分别在 128、48、315 帧取得靶圈实测。按时间保留的颜色边界 P95 分别由 4.55 → 4.52、1.97 → 1.93、6.08 → 5.67 像素。同一曝光可有多个可辨扇区，量到局部弧段的帧数不代表量到了完整圆。[分圈、分扇区及缺测记录](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/rings90.json)
- **S07 原片 02:09.560。** 新增 2,832 个原片冰线和靶圈点。另读得 141 个纸角，与旧包去重后新增 139 个。735 个按时间保留的冰面读点 P95 由 7.98 降至 5.67 像素。F1 中环左缘的六点仍偏，P95 为 21.27 → 20.81。相邻两个广角时刻反算的中环与外环半径比约 0.641，冻结值为 0.672，反算会受相机影响。部分曝光的光心水平投影越过围挡内缘，最大为场地全长的 0.172%。机械支点位于围挡外，现场安装位置缺少实测。[环缘与纸角](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/end/review.md) · [安装与全画幅畸变检查](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/joint90_installation.json)
- **S08 原片 02:28.500–02:29.320。** 近侧蓝线、灰线与遮挡围挡可在相邻帧区分。增加 2,035 个近侧读点，另查 212 点，P95 为 9.81 → 7.77 像素。其中 53 个 lane1 近边读点从 10.67 降至 8.55。另一个旧快摇检查集从 8.73 升至 9.72 像素。第 86 轮的直线复查中有 11 个点经身份复核后剔除，原始行保留。[近冰线及遮挡实物](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/near/review_s08.json) · [快摇旧检查集](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/direct_joint90.json)
- **S10 原片 03:06.280–03:25.740。** 逐帧复查全部 974 帧。对双边可分的直线取中心，14,348 个新增直线点和 48 个 F3/F4 外环色界点进入求解。113 个快速移动或变焦曝光中隔离了 1,231 个缺少二维定位信息的运动候选，之前实际用过 281 个。03:10.360 可看 F3 的薄外缘，03:17.080 可看冰刀前后的近线。按空间保留的 3,156 个直线点 P95 为 6.66 → 6.72 像素，另有六个跨时间保留的外环点为 0.49 → 0.53，样本只覆盖 F3。37 个误读的历史 Ad5/Ad6 纸角已追溯，其中进入第 82 轮实际拟合的同一材料点为零。[移动遮罩](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/s10/mask_s10.json) · [冰线、靶圈与纸角](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/s10/evidence_joint90.json) · [历史纸角追溯](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/s10/paper_round82_trace.json)

## 候选选择与回放核验

第 87–90 轮使用同一套冻结场地的 404 个数值、922 条路径和 26 块广告。第 89 轮将开场 Ad2 的长直笔画角差压到 1.59°，同一端部机位 S07 的历史点 P95 升至 7.37。第 90 轮同时约束长焦字边、广角围挡和近冰线，S07 回到 6.87。四轮九镜头历史同点 P95 依次为 5.264、5.287、5.502、5.315。第 90 轮接受 19 次更新后由控制器停止，尚无数值收敛证明。[第 90 轮求解主日志](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/joint90/solve.jsonl) · [历次参数与诊断](grid_joint90_1201.json)

345,471 个实物曲线拟合点分布在 6,742 帧，另用 166,011 组实测运动对应、858 组原片定位标记。43,330 组相机轨迹参考投影单独登记。对 651 组同帧笔画差分另用原生相机从三维端点重新计算，与求解器的误差记录最大相差小于 0.000001 像素。[笔画因子与开场控制点复核](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material87/check_factors_joint90.json)

最终 MP4 按 1/12800 源时间基逐帧解码，8,666 帧与原片逐一对应，每帧均有可见网格和原片实测标记。回放长 02:53.320，最后一帧始于 02:53.300。音轨截取原片同一段，九处两秒窗口最低相关系数为 0.999886。另从最终有声视频按原片时间截取 13 处，与原片及旧回放并排复查。[逐帧音画核验](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review90/review.json) · [九镜头缩览](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review90/nine_shots.jpg) · [局部对照一](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review90/native_ice_1.jpg) · [局部对照二](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review90/native_ice_2.jpg)
