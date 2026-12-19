# 冈田芽衣 安卡拉站女单自由滑

自由滑第 1 名，132.11 分，第 39 位出场。[ISU 单项成绩](https://results.isu.org/results/season2627/jgptur2026/SEG004.htm) · [Skating ISU 单节目](https://www.youtube.com/watch?v=HZQx6HK8zR8) · [官方全场回放](https://www.youtube.com/watch?v=Rd66CneD9io)

用户已于 2026-12-18 确认机位，指定只拟合 **S01–S14**。单节目 **00:21.000–03:59.600** 共 10,931 帧，原片 PTS 为 268800–3066880，时基 1/12800 秒，步长 256。S15 的 12 帧教练画面仅保留在分镜记录中。见[拟合配置](ptz_reconstruct.json)和[范围与机位表](rebuild_scope.json)。

原转播计时窗口为单节目 **00:21.000–03:59.840**，对应全场 **05:59:35.767–06:03:14.683**。共 15 镜、10,943 个 50 fps 原片显示帧。

00:21.000 配乐起，选手随后展开双臂。03:59.600 是最后一帧选手画面。03:59.620 切到教练，03:59.840 右下角首次显示最终读数 3:36，以此作为表演窗口末帧。选手收势被转播切走。

| 右下角计时 | 单节目 1080p50 | 全场对应画面 |
|---|---:|---:|
| 首次可辨 0:00 | 00:24.260 | 05:59:39.017 |
| 首次进秒 0:01 | 00:24.940 | 05:59:39.700 |
| 首次显示终值 3:36 | 03:59.840 | 06:03:14.683 |

## 逐镜头时间与机位

时间含首、末显示帧。单节目相邻显示帧相隔 0.020 秒；全场按原生 60 fps 换算至毫秒。

| 镜头 | 单节目 1080p50 | 全场 1080p60 | 机位判读 |
|---|---|---|---|
| S01 | 00:21.000–00:51.440 | 05:59:35.767–06:00:06.217 | 长边主机位 |
| S02 | 00:51.460–01:15.480 | 06:00:06.233–06:00:30.233 | 长边副机位 |
| S03 | 01:15.500–01:29.260 | 06:00:30.250–06:00:44.017 | 低位端部 |
| S04 | 01:29.280–01:48.340 | 06:00:44.033–06:01:03.100 | 长边主机位 |
| S05 | 01:48.360–01:54.220 | 06:01:03.117–06:01:08.983 | 长边副机位 |
| S06 | 01:54.240–02:19.840 | 06:01:09.000–06:01:34.633 | 长边主机位 |
| S07 | 02:19.860–02:24.820 | 06:01:34.650–06:01:39.617 | 低位端部 |
| S08 | 02:24.840–02:34.180 | 06:01:39.633–06:01:49.000 | 长边主机位 |
| S09 | 02:34.200–02:44.440 | 06:01:49.017–06:01:59.233 | 长边副机位 |
| S10 | 02:44.460–03:21.420 | 06:01:59.250–06:02:36.217 | 长边主机位 |
| S11 | 03:21.440–03:24.980 | 06:02:36.233–06:02:39.800 | 低位端部 |
| S12 | 03:25.000–03:34.320 | 06:02:39.817–06:02:49.117 | 长边副机位 |
| S13 | 03:34.340–03:50.520 | 06:02:49.133–06:03:05.367 | 长边主机位 |
| S14 | 03:50.540–03:59.600 | 06:03:05.383–06:03:14.433 | 长边副机位 |
| S15 | 03:59.620–03:59.840 | 06:03:14.450–06:03:14.683 | 低位端部（教练，排除） |

原分镜机位依据保留如下。用 S15 末帧 03:59.840 画面中的 7 处围挡蓝纹交点和铆钉，对照 Inga 短节目 03:19.400 的标定画面，三候选机位的第 80 百分位重投影误差为端部 5.89、长边副机位 9.37、长边主机位 14.24 像素。另以本节目开场画面转接对照，同样支持端部。

两路视频分别使用 1/12800 秒和 1/15360 秒时基。10,940 / 10,943 个单节目帧通过双向最近画面检验，其余 3 帧的最佳匹配仍在同一镜头内。

[本地单节目原片（含原声）](<D:/CodexData/RinkSpace_Data/events/ankara_2026/media/originals/HZQx6HK8zR8.av.mp4>) · [两路切点前后帧](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/women_fs_1205/HZQx6HK8zR8/cuts_both.jpg>) · [逐帧对应表](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/women_fs_1205/HZQx6HK8zR8/frame_correspondence.csv>) · [整数 PTS 和机位依据](rebuild_scope.json)

## S01–S14 相机拟合工作版（2026-12-18）

当前使用 `s01_s14_clean01/motion_recovery/native01`，参数包 SHA-256 为 `c38b40100d0aa936e94c8cc54c2437e80bac23f95d838341e6bbdfd78f74510b`。场地沿用 `lane4_side_1118`，同机位共享物理参数，逐镜保存连续摇移、俯仰、变焦和原片整数 PTS。原始分镜文件是运行前签名输入，保留开跑时的 `fit_status`。未登记为最终版。

- [相机参数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/okada_mei_fs/s01_s14_clean01/motion_recovery/native01/export/camera.npz>) · [全片回投](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/okada_mei_fs/s01_s14_clean01/motion_recovery/native01/review/projection.mp4>)，原片 00:21.000–03:59.600。视频右栏显示原片时间和 PTS，含 10,931 帧，50 fps。S15 未进入求解、复核或视频。
- [逐镜统计](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/okada_mei_fs/s01_s14_clean01/independent/native01/shots.csv>) · [三版同点对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/okada_mei_fs/s01_s14_clean01/independent/native01/comparison.csv>) · [高误差时刻](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/okada_mei_fs/s01_s14_clean01/independent/native01/peaks.csv>) · [验收数据](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/okada_mei_fs/s01_s14_clean01/independent/native01/summary.json>)。
- 核验 3,011,894 条几何约束、10,931 个原片曝光和 32,751 个镜内帧间采样时刻。所有读点保留，未使用四层靶圈的中心小圈。几何绝对残差中位数 1.11 像素，P95 为 4.21 像素，171,814 条达到 4 像素。10,189 帧有冰面读点，近景可能仅由围挡或广告约束。
- S01 开场前 3 秒，人物矩形框一度遮掉大部分背景。对大遮挡画面按人物轮廓分带遮挡，142 帧由该帧轮廓直接给出，4 帧由紧邻清晰帧保守扩展遮挡区，其余 14 帧保留矩形框。新增读点均来自对应原帧。按[相同 9,405 个位置复投](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/okada_mei_fs/s01_s14_clean01/independent/native01/opening.json>)，P95 从 5.29 降至 1.32 像素，缺少几何读点的帧数从 45 降至 0。
- 全片发现 16 个间隔的导航匹配主要落在计分牌下沿。扩大计分牌遮挡范围，重新测量这些间隔及其前后 25 帧，合计 140 个间隔。按同一批 10,916 个有效镜内间隔对照，单帧背景位移误差达到 3 像素的间隔从 34 降至 2，峰值从 14.51 降至 3.58 像素。00:23.340 起的一个间隔缺少足够匹配。另用不参与导航的跨两帧模板检查 10,782 个间隔，达到 3 像素的从 68 降至 43。
- 与只换轮廓遮罩的对照版相比，在原 3,015,791 个材料位置上，重算后 2,521 个点新达 4 像素、1,901 个点回到线内，均方根误差从 2.157 变为 2.160 像素。选用此版是因为快速摇镜的跳动明显减少。最后一轮局部修正仅接受 S08 的 19 帧，该步新增越线为 0。两种比较基线见[逐镜对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/okada_mei_fs/s01_s14_clean01/independent/native01/comparison.csv>)。
- 重点复看 S02 原片 01:12.800–01:13.900。01:12.880 画面中 Ad3 右边界有可见横向偏差，单帧读点 P95 为 28.44 像素。剩余两处相邻帧位移误差达到 3 像素的起点是 01:13.060 和 01:13.140。S02 的 01:13.900 和 S12 的 03:26.700，帧间背景位移误差分别从 14.15、14.51 降至 0.58、0.83 像素。01:13.900 仍能看到 Ad4 字样局部水平偏移。

复算时用 [PTZ 统一入口](../../../../docs/PTZ_AUTOMATION.md) 和 [节目配置](ptz_reconstruct.json)，以新输出名执行 `--stage auto --from-navigation s01_s14_clean_nav`，再在该输出上使用同一试验名依次运行 `motion-tracks`、`recover-motion`、`motion-verify`、`motion-video`。数据盘保留[轮廓来源](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/okada_mei_fs/s01_s14_outline01/outline/manifest.json>)、[遮挡传播记录](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/okada_mei_fs/s01_s14_outline02/mask_manifest.json>)、[背景重新读点记录](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/okada_mei_fs/s01_s14_clean_nav/background.json>)和三版独立输出。
