# Stefania Gladki 安卡拉短节目 · 第 99 轮 S02–S10

[完整有声回放（PotPlayer）](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review99r/stefania_gladki_ankara_grid_1080p50.mp4) · [九个镜头的相机参数](camera_joint99_1201.npz) · [参数、取点和回放登记](grid_joint99_1201.json)

原片 **00:32.440–03:25.740**，首尾两帧均包含，共 8,666 帧，50 帧/秒。下列时间都对应画面左上角的源时间。PotPlayer 文件起点对应原片 00:32.440。像素误差按原片 1920×1080 计算。默认比较第 98 轮和本轮在同一原片、同一实物、同一批取点上的距离。P95 表示 95% 的读数落在该距离以内。安卡拉 `lane4_side_1118` 的 404 个场地参数、922 条投影曲线及广告模板均按原登记校验，包括 Ad1 二维码白框。[逐帧时间与取点数](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review99r/coverage.csv)

## S05 围挡上沿和邻近冰线

早先仅凭 01:11.500 的 lane 3 变化约 1.3 像素就否决整版，判断依据不足。本次用同一原片重算了三个版本。源时间 01:10.780 的蓝带和红中线在同一曝光里都能辨认，能直接看出相机修正对远近两处的影响。[三版同点复算](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/joint99r/s05_three_versions.json) · [蓝带原片剖面](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material99/rail/s05-914176-rail-proof.png)

| 原片时间及可见实物 | 第 98 轮 | 蓝带降到 0.44 的试算 | 本轮回放 |
|---|---:|---:|---:|
| 01:10.780 蓝带上沿，49 个实拍边缘读数 | 5.98 | 0.44 | **0.83** |
| 01:10.780 红中线，3 个线心读数 | 5.89 | 22.45 | **5.38** |
| 01:11.500 lane 3，2 个线心读数 | 6.60 | 8.12 | **2.57** |

01:11.420 的蓝带上沿由 4.43 降到 1.85，Ad4 紫纸外缘由 4.39 降到 1.77，白字由 5.21 降到 3.19，B1 由 4.92 降到 1.17。全镜头有 1,931 帧可读蓝带，76,317 个蓝带读数的 P95 从 3.26 降到 1.99。独立核对黄踢脚板下沿，01:10.780 的误差由 2.20 变为 3.41，01:11.500 由 3.17 变为 3.02。该次相机修正覆盖 114 帧。[围挡、字和冰线的连续复核](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/rail99local/final_material_motion_review.json)

## 逐镜头核对

| 镜头与原片时间 | 原片所见及本轮回放 |
|---|---|
| S02 00:32.440–00:37.500 · 低位端部 | 开场 252 组三帧全部可核对，静止纹理与网格的加速度差 P95 为 0.270 像素/帧²。00:34.400，Ad1 的 N、E 左侧笔边仍分别有约 5.0、3.7 像素的反向偏差，Ad2 的 T 两条笔边倾角还差约 1.30°、1.73°。[开场纸边和笔画](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material99/opening/same_exposure_and_full_s02.json) |
| S03 00:37.520–00:55.700 · 主机位 | 00:38.480 拉镜起点，Ad5「40」的两个数字与实物的偏差中位数为 1.05、0.86。00:45.540，Ad12 盾徽左上角横向仍差约 1.1。00:55.680，Ad3 左边缘从 5.16 降到 3.21，B2 有 8 个双边线心，P95 从 1.27 降到 1.20。Ad5–Ad7 共 5 个能辨认的纸边或色边最终相差 0.08–0.82。[B2、Ad3 与邻板实测](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/joint99r/ice_and_paper.json) |
| S04 00:55.720–01:07.860 · 长边副机位 | 00:57.880 的 R1 有 66 个原片取点。有靶圈可见的 371 帧中，337 帧有对应取点，其中 R1 为 53/71 帧。该曝光 R1 的 43 个复核点 P95 为 5.94 → 5.89，R2 的 102 个可用点为 11.05 → 9.15。01:06.120 的 Ad2 左纸角 5.33 → 2.61，字母 I 为 3.79 → 2.13。01:06.560 的 lane 3、lane 4 **各自的右端短线** P95 分别为 9.68 → 8.82 和 4.22 → 5.07。同期 R4 部分弧段仍有较大偏差。[可见靶圈逐圈覆盖](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/joint99r/s04_ring_coverage.json) · [各 lane 右端与广告](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/joint99r/ice_and_paper.json) |
| S05 01:07.880–01:48.120 · 主机位 | 围挡、广告和近景蓝线的详细比较见上表。全镜头 Ad4 白字 P95 从 5.82 降到 2.55，紫纸边从 5.55 降到 3.44。[原片画面分区数据](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material99/review/joint99r/material.json) |
| S06 01:48.140–01:54.120 · 长边副机位 | Ad23 的 SPOR、TOTO 分别在 55、47 帧可读，笔边 P95 从 3.88、6.62 降到 2.14、3.44。01:53.460 用完整图案检验水平偏移，Ad24 盾徽偏右 7.18 → 6.39，Ad25 盾徽偏右 5.03 → 4.21。Ad25 小字整段 P95 为 3.93 → 4.27。徽记在快速横移中仍能看出偏移。[模糊图案逐帧对照](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/side99balance/s06_region_replay.json) |
| S07 01:54.140–02:25.660 · 低位端部 | 02:08.840 右转角 Ad17 的右上纸边横偏 18.43 → 7.01，Ad16 的左纸边 10.80 → 1.59，Ad19 的右纸边 8.19 → 0.68。同处右挡板下缘的偏差中位数 4.70 → 5.68。02:08.240 可辨的 11 个左底线线心 P95 为 7.37 → 8.47。旋转从入转到出转连续追查，整镜头 647 个可读曝光的 ANKARA 笔边 P95 为 **11.76 → 2.28**。02:11.500 的 5 笔相差 0.50–1.89，02:20.740 的 4 笔相差 0.23–1.53。[转角与左底线](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/end99balance/source_review.json) · [全段笔画](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material99/review/joint99r/material.json) |
| S08 02:25.680–02:48.860 · 主机位 | 02:27.660 远挡板取连续深蓝带的上沿，远侧有 8 个已确认取点，近侧蓝色护板靠冰一侧有 66 个。复读同类远缘的 68 帧、820 个位置，P95 从 2.98 降到 2.29。02:46.300 的远侧蓝带 2.90 → 1.97，另测的下方黄沿 2.59 → 3.50。[蓝带同位置读数](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material99/review/joint99r/material.json) |
| S09 02:48.880–03:06.260 · 长边副机位 | 02:56.760 的 Ad1 字边合计 P95 为 10.37 → 4.61，右底线偏差中位数 9.94 → 7.71。02:57.020 的右底线仍差 8.55，Ad1 右边两个纸角横向仍差约 3.4、4.0。右底线 168 帧、2,055 个线心的 P95 为 **14.72 → 13.12**。整段 ALL 和 ONE 笔边明显改善，SKATING 为 4.48 → 4.69，整张广告纸边为 4.39 → 5.06。88 帧原片对白框留白的复核在 02:57.020 量得约 3.8 像素的高度差，沿用冻结模板。[文字与右底线](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material99/review/joint99r/material.json) · [纸角](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/side99balance/paper_guard.json) · [二维码实测](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material99/feasibility/s09-vertical-collinearity.json) |
| S10 03:06.280–03:25.740 · 主机位 | 末段 756 个可读曝光包含 3,981 条 ANKARA 笔边，P95 为 **5.27 → 1.71**。03:13.980 的白字中位数 4.09 → 0.62，P95 5.70 → 2.00。近景 C0 同一曝光中位数 1.48 → 0.71，P95 2.77 → 3.02。同期 Ad6 纸边仍有约 4–5 像素偏差。[末段逐曝光读数](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material99/review/joint99r/material.json) |

S07 另用 292 个曝光的 15,761 个原片剖面点同时核对 F2 的近弧和远弧。在这批读数上，第 98 轮、先修字的中间版、本轮回放的偏差中位数分别为 1.78、4.45、2.05，P95 分别为 5.72、8.90、6.16。压回中间版新增的圈弧偏移后，前景近弧 P95 仍为 6.79。此处取点参与调参，结果描述这段原片的贴合程度。最新回放包含新增的 22,477 个原片 F2 读数。[F2 近弧与远弧](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/f2final99/source_review.json) · [原片取点登记](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/joint99r/observations/receipt.json)

## 网格跳动

在 8,648 组镜头内相邻三帧中，有 8,630 组能用至少三个相隔足够远的静止纹理区域核对。全片画面实测与模型的速度差 P95 为 0.616 → 0.622 像素/帧，加速度差 P95 为 0.704 → 0.700 像素/帧²。S09 的 02:53.960、02:53.980 曾出现连续两次反向回摆，空间留出的实拍纹理误差中位数从 1.869、1.692 降到 0.563、0.388 像素/帧²。S02 的最大值仍为 0.524。[全片逐组运动核查](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/trajectory/joint99r/audit.json) · [S09 回摆原片](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/pulse99/comparison_shape_material.json)

S03 的 3 组和 S08 的 15 组缺少足够分散的静止纹理。S03 的 00:38.480 是全片最大三帧差所在位置，6 个高差异区域集中在同一条运动模糊的蓝线上。沿线、跨线差异中位数分别是 2.17、0.73 像素/帧²，这里对沿线运动的约束较弱。[00:38.480 原片与测量方向](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material99/whole/s03_38.480_blue_line_aperture.json)

## 相机参数和轨迹

按曝光中心、传感器上下行及相邻曝光间隙，共核对 34,655 个时刻。三个机位的机械支点都在围挡外。焦距为正，旋转矩阵正交且方向正确，畸变映射在传感器范围可逆。S08 在 02:28.120 快速横移，固定纹理实测 56.61 像素/帧，模型为 55.91。[三机安装及全传感器检查](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/joint99r_installation.json)

低位 S07 在 02:22.360–02:25.480 有 157 帧的光学投影中心在平面图上越过围挡，最大距离为 0.001305 个场长。同期机械支点在围挡外，光学中心高度高于挡板。现场缺少入瞳行程、云台限速和变焦编码器记录，无法独立确认这个幅度及各参数的瞬时极值。[逐机位的物理极值与原片对照](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/finalqa/joint99r/physical_events.json)

## 回放文件核验

成片为 2560×1144，H.264 视频和 AAC 原声，时长 173.320 秒。解码校验了全部 8,666 帧和对应的源时间戳。逐帧登记包含 1,772,774 个实际显示的原片取点。另抽取 41 个源曝光、59 处原尺寸画面，将原片、第 98 轮和本轮成片同帧对照。这些曝光中 12,891 个应显示红点的位置均在成片像素中复核到。9 段源声音频的最低相关系数为 0.99989。 [解码与声音核验](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/cont_review99r/review.json) · [逐镜头同帧对照](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/finalqa/joint99r/matched_playback.json) · [S05–S07 原片与两轮回放对照](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/finalqa/joint99r/original_R98_R99_1.jpg) · [F2、Ad1 与末次旋转对照](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/material96/finalqa/joint99r/original_R98_R99_2.jpg) · [完整求解与导出日志](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/stefania_gladki_sp/fit_1125/joint99final/solve.jsonl)
