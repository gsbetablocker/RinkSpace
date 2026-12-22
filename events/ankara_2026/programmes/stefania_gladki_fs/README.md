# Stefania GLADKI 安卡拉站女单自由滑

自由滑第 3 名，118.07 分，第 33 位出场。[ISU 单项成绩](https://results.isu.org/results/season2627/jgptur2026/SEG004.htm) · [Skating ISU 单节目](https://www.youtube.com/watch?v=ztqQXxNBjLU) · [官方全场回放](https://www.youtube.com/watch?v=Rd66CneD9io)

表演范围为单节目 **00:19.400–04:07.860**，对应全场 **05:08:09.200–05:11:57.750**。共 13 镜、11,424 个 50 fps 原片显示帧，原片 PTS 为 248320–3172608，时基 1/12800 秒，步长 256。用户于 2026-12-17 确认下表全部机位。

**相机参数暂定最终版**　2026-12-19 用户指定 `refine03`。后续人体与鞋刀拟合使用[相机登记](provisional_final_1219.json)和[冻结参数包](camera_refine03.npz)，覆盖全部 S01–S13。历史对照包 [frozen_native02.json](frozen_native02.json) 与 [camera_native02.npz](camera_native02.npz) 保留不变。

选取 00:19.400 的举臂定姿作为审阅起点。约 00:22.400 可辨持续乐音，约 00:27.800 手臂开始下落。停表后选手在围挡旁保持后仰，取 04:07.860 为起身前的末帧。

| 右下角计时 | 单节目 1080p50 | 全场对应画面 |
|---|---:|---:|
| 首次可辨 0:00 | 00:28.140 | 05:08:17.933 |
| 首次进秒 0:01 | 00:28.900 | 05:08:18.700 |
| 首次显示终值 3:39 | 04:06.800 | 05:11:56.700 |

## 逐镜头时间与机位

时间含首、末显示帧。单节目相邻显示帧相隔 0.020 秒；全场按原生 60 fps 换算至毫秒。

| 镜头 | 单节目 1080p50 | 全场 1080p60 | 机位判读 |
|---|---|---|---|
| S01 | 00:19.400–00:34.980 | 05:08:09.200–05:08:24.783 | 长边主机位 |
| S02 | 00:35.000–00:44.820 | 05:08:24.800–05:08:34.617 | 长边副机位 |
| S03 | 00:44.840–00:56.300 | 05:08:34.633–05:08:46.100 | 低位端部 |
| S04 | 00:56.320–01:16.560 | 05:08:46.117–05:09:06.383 | 长边主机位 |
| S05 | 01:16.580–01:21.580 | 05:09:06.400–05:09:11.400 | 长边副机位 |
| S06 | 01:21.600–01:28.600 | 05:09:11.417–05:09:18.417 | 低位端部 |
| S07 | 01:28.620–02:02.340 | 05:09:18.433–05:09:52.167 | 长边主机位 |
| S08 | 02:02.360–02:11.100 | 05:09:52.183–05:10:00.967 | 低位端部 |
| S09 | 02:11.120–02:29.820 | 05:10:00.983–05:10:19.683 | 长边副机位 |
| S10 | 02:29.840–02:47.980 | 05:10:19.700–05:10:37.883 | 长边主机位 |
| S11 | 02:48.000–03:16.360 | 05:10:37.900–05:11:06.267 | 长边副机位 |
| S12 | 03:16.380–03:22.860 | 05:11:06.283–05:11:12.767 | 低位端部 |
| S13 | 03:22.880–04:07.860 | 05:11:12.783–05:11:57.750 | 长边主机位 |

两路视频分别使用 1/12800 秒和 1/15360 秒时基。11,423 / 11,424 个单节目帧通过双向最近画面检验，其余 1 帧的最佳匹配仍在同一镜头内。

[本地单节目原片（含原声）](<D:/CodexData/RinkSpace_Data/events/ankara_2026/media/originals/ztqQXxNBjLU.mp4>) · [两路切点前后帧](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/women_fs_1205/ztqQXxNBjLU/cuts_both.jpg>) · [逐帧对应表](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/women_fs_1205/ztqQXxNBjLU/frame_correspondence.csv>) · [整数 PTS 和机位依据](rebuild_scope.json)

## S01–S13 相机参数暂定最终版（2026-12-19）

本版来自 `auto_1217_fs2/motion_recovery/refine03`，以 `native02` 为运动参考重标定同机位共享物理相机与二次变焦径向畸变，并在零留出条件下联合全片原帧补测约束重算连续摇移、俯仰与变焦。

数据盘 `events/ankara_2026/programmes/stefania_gladki_fs/auto_1217_fs2/motion_recovery/refine03/` 下保留以下复核文件。

- 全片回投，原片 00:19.400–04:07.860 · `review/projection.mp4`
- 原始导出 · `export/camera.npz`
- 汇总记录 · `summary.json`
- 逐镜指标 · `metrics.csv`
- 机位重标定记录 · `mounts.json`

- 全片 3,603,792 条几何观测（含近端围挡上沿、长边副机位右球门线、宽蓝线 B2 及广告边界/文字补测 117,594 点）全部进入求解，3,368,912 点残差 `< 4 px`，119,666 点回到 `4 px` 内；S11 中焦段（`f ≈ 6635 px`）`Ad4` 左边界与右侧 `JUNIOR GRAND PRIX` 字样在消除副机位归一化 `k1` 箱式截断后，P95 由 `10.23 px` 降至 `2.53–2.76 px`。
- 11,411 个镜内相邻曝光间隔的背景位移角度残差中位数由 `0.234` 降至 `0.200 px`，P95 由 `0.697` 降至 `0.495 px`，峰值由 `3.084` 降至 `1.507 px`（`>= 3.0 px` 由 2 降至 0）；跨两帧角度残差（11,201 个间隔）P95 由 `1.099` 降至 `0.611 px`（`>= 3.0 px` 由 15 降至 0）。
- 复算使用 `rinkspace ptz-reconstruct events/ankara_2026/programmes/stefania_gladki_fs/ptz_reconstruct.json --output auto_1217_fs2 --ground-reference auto_1217_fs2/motion_recovery/native02/summary.json --trial-id refine03 --stage trajectory-refine` 与 `trajectory-video`。参数包 SHA-256 为 `3ef1ed3e0188f054c712a00f1e1e4012fbf47e0fedb56934506fb3ab6220b003`。

## 2026-12-17 自动重建工作版

13 镜机位已经用户确认。使用[单节目配置](ptz_reconstruct.json)和冻结场地 `lane4_side_1118` 完成 `auto_1217_fs2`，未登记。范围文件是运行前签名输入，保留当时的 `fit_status`。第一次运行因目标像素字段兼容问题中止，记录保留在数据盘 `auto_1217_fs/auto.log`。

- [相机参数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_fs/auto_1217_fs2/export/camera.npz>) · [投影视频](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_fs/auto_1217_fs2/review/projection.mp4>)，原片 00:19.400–04:07.860。
- [独立验收](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/ring_audit/stefania_gladki_fs_auto_1217_fs2/independent/report.md>) · [逐镜结果](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/ring_audit/stefania_gladki_fs_auto_1217_fs2/transfer/cases.csv>)。自动选择后直接复核 125 段、3,296 帧。开场 117 帧缺少场地测量行，S08 最后两帧间的背景位移仍超限。
- 复验用 [PTZ 自动化说明](../../../../docs/PTZ_AUTOMATION.md) 的 `transfer-check`，显式指定 `--output auto_1217_fs2`。独立重跑时指定新的输出目录。
