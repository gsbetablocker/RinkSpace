# 安卡拉站四套短节目人体与鞋刀复核 · 2026-11-30

四套节目均以冈田原有的回放画面格式显示完整 SMPL-X 人体、左右鞋刀和源时间。各节目的正式入口、完整视频和可按源时间求值的参数见[登记索引](body_trajectory_review_1130.json)。

| 节目 | 裸足模型高（厘米） | 质心加速度峰值修前 → 修后（米/秒²） | 任一处非邻接表面相交的原生帧 | 任一刀刃最低点低于模型冰面 2 厘米的原生帧 |
|---|---:|---:|---:|---:|
| [冈田芽衣](programmes/okada_mei_sp/fit_v11/body_motion_pass_1130.json) | 152.67 | 114.0 → 103.0 | 2,674 → 2,674 | 216 → 216 |
| [Nayeon Ko](programmes/nayeon_ko_sp/body_motion_pass_1130.json) | 156.00 | 59.9 → 59.9 | 2,525 → 2,270 | 7 → 7 |
| [金书贤](programmes/jin_shuxian_sp/body_motion_pass_1130.json) | 155.30 | 87.2 → 80.5 | 1,840 → 1,843 | 571 → 571 |
| [金晨曦](programmes/chen_xi_jin_sp/body_motion_pass_1130.json) | 152.43 | 72.9 → 72.9 | 1,745 → 1,745 | 347 → 342 |

质心和双刀每 5 毫秒求值，在前后各 20 毫秒处作中心差分。网格相交按 33,688 个原生曝光逐帧检验完整鞋壳、刀齿、钢刃和人体的非邻接部位。抓靴、双手相触也可能产生面片相交，重点动作另按部位检查穿入深度。冰面一栏用于找回录像中的可疑段。局部冰面高度、鞋刀姿态、刀齿接触均有估计误差。四跳依登记的腾空时段逐项核对质心与重力抛物线的偏差。

**Ko** 以用户指定的 2025 年 4 月、9 月同框照片估计 155–157 厘米为依据，采用中点 156 厘米，官方裸足身高仍无实测资料。重新求取体形、质量分布和平移并复核双腿。原片 00:47.660 右刀最低点的竖向偏差约 47.2 → 4.0 像素，刀尖横向仍差约 14 像素。全片自动轮廓高度误差中位 11.21 → 8.81 像素，自动人体关节点中位 7.53 → 9.62 像素。原片 00:47.620 的右钢刃及部分肩、髋退步。即便全片相交帧数减少，局部仍有穿入，例如 00:52.900 的左鞋与右脚。[身高与像素复核](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_motion_pass_1130/ko_stature156_report.md) · [局部相交深度](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_motion_pass_1130/ko_surface_spot_depths.json)

**金书贤** 在原片 01:29.400–01:39.460 的第一段飞入燕式转中，按连续原片重建浮鞋绕行相位和支撑刀方向，再优化右肩、肘、腕以减少碰撞。首段净圈数保持 6.807 圈，整组左浮刀端速度峰值 27.84 → 13.14 米/秒，右支撑刀角速度峰值 4117 → 1527 度/秒。01:32.500 浮靴仍有约 48 像素误差，抓靴处右臂与腿、头仍有模型穿入。该次修订未使用 Hermes 封存标注评分。[燕式转取点、相位和穿入检查](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_motion_pass_1130/jin_camel_1130_review.md)

**金晨曦** 3F 起跳前纠正了右腕跟错手。3F 滑出 00:53.900 / 00:54.020 两条留出钢影中位误差 13.14 → 1.66 像素，3T 滑出 00:55.660 左浮刀已有留出读点 45.24 → 14.98 像素。3T 落冰仅调 00:55.000、00:55.020 两个原生曝光的左腿，兼顾帧间刀尾加速度、原片和左右腿实体穿入。03:13.500 前后的左刀、鞋头、鞋跟和鞋口共同参与求解。两处靴心仍较前版偏约 4 像素。真实撑冰翻转、腾空、下劈和跪滑沿用原片证据。钢刃及关节的帧间尖峰仍存在。[逐部位像素与运动检查](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_motion_pass_1130/chen_verify_chen_source_verified_1130.json)

**冈田芽衣** 在 00:26.480–00:27.100 的单足滑行、02:42.550–02:43.220 的抓足旋转、03:00.380–03:01.040 的直立旋转中，沿相机视线修正质心的短时往返。三段局部加速度峰值分别为 114.0 → 81.7、81.3 → 69.5、111.7 → 97.6 米/秒²。逐帧靴廓误差增量中位均为零，所有原先可读的钢刃和靴廓观测仍可见。00:26.870 与 03:00.505 的帧间网格各新增一对相交面。既有的膝轴异常仍在，例如右膝 00:53.200 的有符号屈曲约 −78°。原有鞋刀装配和回投画面格式继续使用。[源像素与帧间网格检查](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_motion_pass_1130/okada_glide_guarded_surface.json)

按同一源 PTS 比较了四套节目的 120 个动作窗口和 58 次切镜。抽查原片可见金晨曦 01:08.200–01:09.460 在左脚两次半转之间留有滑弧，符合连续三字转。金书贤 02:39.620–02:40.460 在行进中完成左脚捻转。Ko 02:40.020–02:41.260 前腿深屈、后腿伸展拖刀后起身。账内分别记录可辨的支撑脚和动作，以及不可辨的刃向。[修前动作数据](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_motion_pass_1130/four_actions_before.json) · [修后动作数据](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_motion_pass_1130/four_actions_after.json) · [原片步法抽帧](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_motion_pass_1130/source_steps.jpg)

## 上一轮身高校准与鞋刀装配

当时四套均使用同一 SMPL-X Neutral 基础模型，完整鞋刀随各自踝关节运动。冈田原版是显示参照。另三套使用各自的裸足体形、鞋楦与安装参数，正式 3D CMD 和原片回投读取同一份节目参数。[四套参数登记](body_trajectory_review_1130.json)

| 节目 | 裸足模型身高 | 当时版本 |
|---|---:|---|
| 冈田芽衣 | 152.67 厘米 | [原有回放](programmes/okada_mei_sp/fit_v11/body_refit_1130.json) |
| 金书贤 | 155.30 厘米 | [工作版与回投](programmes/jin_shuxian_sp/body_stature_1130.json) |
| 金晨曦 | 152.43 厘米 | [工作版与回投](programmes/chen_xi_jin_sp/body_stature_1130.json) |
| Nayeon Ko | 163.47 厘米 | [工作版与回投](programmes/nayeon_ko_sp/body_stature_1130.json) |

金书贤和金晨曦使用各自 ISU 身高作为软约束。Ko 的身高来自原片与相机模型。逐帧回放核对覆盖另外三套的 25,359 个曝光，包括人体表面、踝姿、鞋刀实体、质心与源时钟。冈田的独立鞋踝旋转接口在登记参数里取单位旋转，上帮形状全程固定。另三套采用踝局部坐标保存刚体鞋刀。两条轨迹求值实现和各选手的鞋面截面数仍有差别。

贴合还存在局部误差。Ko 原片 00:47.660 可见蓝色刀线偏低。金书贤 62 条可见钢刃片段的检查误差中位数由 4.54 像素升至 6.04 像素。金晨曦跪滑修正后，原片 03:16.380 的右膝仍有约 29 像素误差。各工作版登记附有对应原片核对记录。

## 调整身高及鞋刀前的原片与物理检查

按原片 PTS 对齐相机、连续人体姿态、双刀和质量模型质心。对 33,688 个原生曝光和含这些曝光在内的 134,740 个等间距时刻求值，步长 5 毫秒。每个镜头分别算刀头、刀中、刀尾、腕与质心的运动变化，另读出所有 58 处切镜前后相邻三步在冰场坐标中的位移。镜头切换处分别用两台相机做回投。开发读点、封存读点、模型几何检查的分母各自保留。

| 节目与该轮哈希前缀 | 原片时间 | 原生曝光／镜头 | 原片动作窗口 | 整刃低于模型冰面 2 厘米的曝光 | 鞋壳低于该线的曝光 |
|---|---|---:|---:|---:|---:|
| 冈田芽衣 · 938d6e42fa4b | 00:22.120–03:08.680 | 8,329／9 | 45 | 216 → 216 | 17 → 17 |
| 金书贤 · b508d635c389 | 00:32.300–03:20.720 | 8,422／24 | 18 | 603 → 377 | 159 → 102 |
| Nayeon Ko · e9ef9b196f35 | 00:20.800–03:08.420 | 8,382／9 | 34 | 0 → 0 | 0 → 0 |
| 金晨曦 · dd45ba30f7de | 00:27.040–03:18.120 | 8,555／20 | 23 | 519 | 295 |

表中把每只钢刃的整段显示几何取最低点，只要任一侧越线便计一次。该轮冈田使用含刀齿的钢刃与固定形状的鞋帮，金晨曦使用分件鞋刀，金书贤和 Ko 使用各自的鞋壳与代表性刀线。跨版本比较要核对所取的刀刃材料位置。模型冰面的 2 厘米用于筛查，未以刀刃强制接地反推人体。未辨明的承重、内外刃及被挡材料位置保留为推断。Ko 的拟合起点为原片 00:20.800。

动作窗口沿用每套节目各自的原片台账，包括腾空与起落、支撑脚换脚、旋转、单足进出弧线和捻转等有记录的动作。逐窗列出所读动作、承重或肢体标签、质心水平路径长及净位移、垂直范围与左右刀中路径长。切镜处单个曝光间隔最大质心位移分别为 17.1、12.2、12.7 和 16.0 厘米，同时列出上下一个间隔便于区分滑行和切镜异常。步法命名的依据可回查逐项原片记录。[120 个动作窗口和 58 处切镜的逐项数值](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_review_1130/four_action_windows.json) · [计算入口](tools/review_body_action_windows.py) · [全片连续几何与运动检查入口](tools/audit_body_programmes.py)

### 四跳的腾空质心

下表为各自已登记腾空窗内，质心相对水平匀速、竖直重力抛物线的三维残差 RMS，单位厘米。3F 与 3T 是连跳中的两个独立腾空段。抛物线残差检验的是平移轨迹；四肢收放、旋转轴和两鞋互穿需要由网格与原片另查。

| 节目 | 3F | 3T | 2A | 3Lz |
|---|---:|---:|---:|---:|
| 冈田芽衣 | 0.68 | 0.13 | 0.53 | 0.38 |
| 金书贤 | 0.62 | 0.55 | 0.38 | 0.14 |
| Nayeon Ko | 0.08 | 0.26 | 0.48 | 0.04 |
| 金晨曦 | 2.25 | 1.06 | 0.03 | 0.62 |

## 三套工作版

**冈田芽衣。** 对股骨、胫骨绕骨段轴的扭转重求，在踝部补偿旋转以保留原片鞋刀位置。39 个候选区间逐段比较可见轮廓和身体表面，保留 31 个。保留段的非相邻表面相交曝光数 359 → 353，两个曝光正中间的相交时刻数 369 → 362，两个检查集合均未新增相交时刻。按该模型校准的膝轴，左、右膝有符号角小于 −35° 的原生曝光数由 35、71 降至 25、56。01:42.580 的异常角由 −80.28° 减至 −62.63°，仍然明显。全片 5 毫秒采样的 22 个骨架节点和双刀头中尾位置保持数值一致，质量模型质心最大改变量 1.41 毫米。右膝 00:53.200、左膝 03:05.740 仍需重建。前述角度是模型分解量，原片不能直接测得膝关节轴向旋转。[逐段取舍](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/okada_mei_sp/joint_motion_1121/whole_anatomy_1122/knee_review_1130/source_surface_guard.json) · [全片结果](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_review_1130/okada_final.json) · [当时登记](programmes/okada_mei_sp/fit_v11/body_refit_1130.json)

**金书贤。** 463 版 → Hermes 锁定版 → 本轮，整刃越线为 603 → 385 → 377 个曝光，鞋壳为 159 → 112 → 102。最后一步以旋转进入切镜后的真实刀线、膝位和鞋位联合调整左腿，原片 02:51.220 处左刀最低点从 −11.06 → −10.22 → −3.55 厘米。8 个能读刀向的曝光，模型刀头与刀尾纵向像素差的中位数由 44.46 降至 15.37 像素，原片在这段接近水平。刀中点对原片的误差中位数维持 2.64 像素。实际改动之外，原片 170.88 秒之前及 171.67 秒之后的 5 毫秒采样相对 Hermes 父版保持一致。[刀线与人体逐项结果](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_review_1130/jin/jin_spin.json)

同一套历史读点上，相对 463 版，62 个有左右身份的跳跃刀线复查读数中位误差 4.68 → 4.54 像素，最差 30.23 → 28.63 像素。43 个鞋中心中位误差 13.16 → 13.31 像素，39 个腕部 13.87 → 13.05 像素。另 100 个参与拟合的刀线读数中，最差值 19.49 → 24.99 像素。最深的剩余左刀越线在 01:47.900，达 6.74 厘米。3F 原片 00:59.805 仍有约 4.97 厘米的异鞋壳穿入，该时间不在本轮切镜改动范围内。半包鞋的鞋筒可见性与钢刃分开记录。旧原始读点与已裁定两脚身份的跳跃读点均可追溯，本表采用后者。[配对原片读点](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_review_1130/jin_shuxian_sp_pixels.json) · [旧读点协议复算](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_review_1130/jin_pre_adjudication_pixels.json) · [当前登记](programmes/jin_shuxian_sp/body_refit_1130.json)

**Nayeon Ko。** 以本人鞋壳约束前足，并在保持鞋刀动作的条件下局部修正膝或手臂。左、右脚组织穿出各自鞋壳超过 5 毫米的原生曝光数 36、213 → 0、0，5 毫秒采样 142、852 → 0、0。新轨迹两侧鞋内该项最大误差分别为 2.65 和 2.05 毫米，对应模型几何。质心的最大变化在数值舍入范围内，双刀头中尾位置最大改变约 0.35 毫米，身体节点最大改变 1.17 厘米。27 个常规鞋心、43 个旋转鞋心和 6 个可认脚别的跳跃刀段，原片误差中位数新旧取两位小数分别为 9.73、10.38、6.38 像素。旋转鞋心仍有最大 53.22 像素误差。鞋内修正初版在身体其他接触部位新增 7 个超过 5 毫米的曝光；进一步重算后相对旧版剩 1 个新增曝光，原片 01:24.600 为 5.05 毫米，全节目该项 869 → 870，最深约 27.1 毫米。[鞋内全片和帧间检查](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_review_1130/ko_guard_5ms.json) · [全身三版逐曝光比较](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_review_1130/ko_skin_comparison.json) · [原片读点](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_review_1130/nayeon_ko_sp_pixels.json)

另修复 Ko 的回放缺失既有下颌和眼部旋转的问题。原先同帧头面部网格相对回投可差 2.84 厘米。当前 3D 回放和回投使用同一组关节旋转。视线朝向仍缺少独立原片标定。[逐顶点验算](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_review_1130/ko_guard_replay.json) · [当前登记](programmes/nayeon_ko_sp/body_refit_1130.json)

## 金晨曦 542 的对照结果

本轮原样检查最新 542 版。模型钢刃越线涉及 519 个原生曝光、2,073 个细采样时刻，左刀最深位于 03:13.530（10.12 厘米），右刀最深位于 00:55.005（9.45 厘米）。3F 与 3T 的质心残差居四套中最高。已有的 28 个局部原片读数包括 10 个左腕、9 个右鞋、4 个右膝、5 个可见右刀段，各自误差中位数为 2.84、13.21、5.06、0.26 像素。这些曝光覆盖有限，特别是落冰、浮腿打开与结尾劈叉时的深度。该节目继续使用原有 542 参数。[原片检查](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_review_1130/chen_xi_jin_sp_pixels.json) · [全片逐镜头和腾空检查](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_review_1130/chen542.json) · [原工作版](programmes/chen_xi_jin_sp/body_review_542.json)

## Hermes 预留评分和实际交付核验

根据本轮授权，通过原封存入口对金书贤的 8c3e943a36… 锁定候选评分一次。覆盖 13 个窗口、65 张原图、26 个端点曝光。绝对位置有 104 个点、19 个范围、33 个不可读项。点误差中位数 7.23 像素，P90 为 19.60，最大 42.71；18 项超过所读点的容差半径。19 个范围有 2 个超界，最差的鞋底在原片 01:35.500 超界 134.47 像素。同镜位移有 49 个点、10 个范围、19 个不可读项；点误差中位数 5.46 像素，P90 为 17.47，均在各自容差内。与封存的 463 对照比较，绝对点误差中位数同为 7.23，位移中位数 5.85 → 5.46。新修切镜版本 b508d635… 仅有上面的开发性复核，未对它重复使用预留评分。[一次性评分原件](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jin_shuxian_sp/body_motion_1123/quality_1128/review_holdout.json) · [锁定参数与校验值](D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jin_shuxian_sp/body_motion_1123/quality_1128/review_frozen_parameter.json)

三个新工作版均核对了实际播放器缓存与连续函数在每个曝光的 10,475 个身体顶点、22 个身体关节、双鞋刀及质心，最大坐标分量差均小于 0.006 毫米。回投逐帧与原片 PTS 对齐，并分别抽取 205、207、206 张解码画面核对图像内容。输出采用单画幅、人体与鞋刀节点、源时间。冈田与 Ko 带节目音轨；金书贤本地登记原片只有视频流。这里分别记录模型数值、可读画面和未解决反例，三套仍为工作版本。[冈田视频核验](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_review_1130/okada_verified_video.json) · [金书贤视频核验](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_review_1130/jin_verified_video.json) · [Ko 视频核验](D:/CodexData/RinkSpace_Data/events/ankara_2026/diagnostics/body_review_1130/ko_guard_verified_video.json)
