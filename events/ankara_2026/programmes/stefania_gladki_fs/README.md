# Stefania GLADKI 安卡拉站女单自由滑

自由滑第 3 名，118.07 分，第 33 位出场。[ISU 单项成绩](https://results.isu.org/results/season2627/jgptur2026/SEG004.htm) · [Skating ISU 单节目](https://www.youtube.com/watch?v=ztqQXxNBjLU) · [官方全场回放](https://www.youtube.com/watch?v=Rd66CneD9io)

表演范围为单节目 **00:19.400–04:07.860**，对应全场 **05:08:09.200–05:11:57.750**。共 13 镜、11,424 个 50 fps 原片显示帧。用户于 2026-12-17 确认下表全部机位。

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

## 2026-12-17 自动重建工作版

13 镜机位已经用户确认。使用[单节目配置](ptz_reconstruct.json)和冻结场地 `lane4_side_1118` 完成 `auto_1217_fs2`，未登记。范围文件是运行前签名输入，保留当时的 `fit_status`。第一次运行因目标像素字段兼容问题中止，记录保留在数据盘 `auto_1217_fs/auto.log`。

- [相机参数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_fs/auto_1217_fs2/export/camera.npz>) · [投影视频](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_fs/auto_1217_fs2/review/projection.mp4>)，原片 00:19.400–04:07.860。
- [独立验收](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/ring_audit/stefania_gladki_fs_auto_1217_fs2/independent/report.md>) · [逐镜结果](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/ring_audit/stefania_gladki_fs_auto_1217_fs2/transfer/cases.csv>)。自动选择后直接复核 125 段、3,296 帧。开场 117 帧缺少场地测量行，S08 最后两帧间的背景位移仍超限。
- 复验用 [PTZ 自动化说明](../../../../docs/PTZ_AUTOMATION.md) 的 `transfer-check`，显式指定 `--output auto_1217_fs2`。独立重跑时指定新的输出目录。
