# 安卡拉 2026 复核日志

[返回赛事目录](README.md) · [查当前公开登记](public_results.json)

本页保留各轮试验当时的版本、残差、失败记录与本机工作链接。盘符链接需要对应的本机数据盘。下文的“当前”指各段记录时的状态，后续登记以赛事目录为准。

本赛事以四套短节目联合建场，并在同一冻结冰场上拟合 [Stefania GLADKI 短节目](programmes/stefania_gladki_sp/README.md)的九个镜头。取点定义、场景参数及名义模板见[场景入口](scene/README.md)。

[1210 参考几何](scene/reference_1118_1210.json)已于 2026-12-10 登记，供对照广告细节和围挡缺口使用。[暂定最终几何](scene/current_fit.json)仍为 1118，五套节目沿用原绑定。

## 227 张原片的场地与三机复核

227 帧按原片整数 PTS 核对，主机 96 帧、副机 63 帧、端机 68 帧。F133（PTS 114124800，时基 1/15360）由用户确认是副机位。先固定 1118 标定三机，再联合拟合冰场、围挡、26 块广告及其内部图案。候选保留 8 处实心红点，补取了红色 C 线、Ad14 二维码、Ad5 周年小字等实测轮廓。

A002 左端围挡缺口的读点已撤下。缺口右侧正常蓝顶的斜率、左球门区蓝漆外弧和 Ad20 面板右边仍有可见偏差。正式场地沿用 1118。[原片局部对照与未解问题](<D:/CodexData/RinkSpace_Data/events/ankara_2026/calibration/joint227_native_1206/material_report.html>) · [本次候选参数与观测来源](<D:/CodexData/RinkSpace_Data/events/ankara_2026/calibration/joint227_native_1206/material_candidate.json>)

<a id="暂定最终版本"></a>
<a id="当前四节目完整取点修复"></a>
## 四节目共同几何与完整回放

[当前指定记录](scene/current_fit.json)指向冻结的联合登记 `s14_boards_1118`；其共同冰场数值是 `lane4_side_1118`。以下为原片首末帧（含两端），均为 50 fps：

| 冰场与相机登记 | 镜头 | 原片首末帧 | 曝光数 |
|---|---|---|---:|
| [冈田芽衣](programmes/okada_mei_sp/s14_boards_1118.json) | S01–S09 | 00:22.120–03:08.680 | 8,329 |
| [金书贤](programmes/jin_shuxian_sp/s14_boards_1118.json) | S01–S24 | 00:32.300–03:20.720 | 8,422 |
| [Chen Xi Jin](programmes/chen_xi_jin_sp/s14_boards_1118.json) | S01–S20 | 00:27.040–03:18.120 | 8,555 |
| [Nayeon Ko](programmes/nayeon_ko_sp/s14_boards_1118.json) | S02–S10 | 00:20.800–03:08.420 | 8,382 |

本版工程复核覆盖 62 个镜头、33,688 个源曝光。各节目登记记录完整网格回放的覆盖范围。整片视觉验收待完成。[版本说明](scene/s14_boards_1118.md) · [冈田芽衣人体轨迹暂定最终版](programmes/okada_mei_sp/README.md#人体与足鞋结果) · [金晨曦人体轨迹暂定最终版](programmes/chen_xi_jin_sp/README.md#人体与鞋刀) · [金书贤人体轨迹暂定最终版](programmes/jin_shuxian_sp/README.md#人体与鞋刀) · [高娜妍人体轨迹暂定最终版](programmes/nayeon_ko_sp/README.md#人体与鞋刀)

### 短节目人体与鞋刀

2026 年 12 月 17 日对照原片更新五套短节目。复查原有 873 帧、14 次跳跃及新增标记，共 1,594 帧。保留 42,164 个原始曝光的整数 PTS，原生与网页轨迹各验收 8,431,805 个时刻，速度曲线和读数覆盖全片。[本次原片复核](SOURCE_REVIEW_1217.md) · [前版验收](REVALIDATION_1217.md)。

| 节目 | 当前指定/工作基线 | 登记入口与 3D 启动器 |
|---|---|---|
| 冈田芽衣 | `25c5cd00ff7c`（`v4_source_review_1217`，2026-12-17 暂定最终版） | [登记](programmes/okada_mei_sp/body_provisional_final_1217b.json) · [3D 回放](programmes/okada_mei_sp/START_LATEST_3D.cmd) |
| 金书贤 | `52fea94d7a4f`（`v4_3t_landing_fix_1219`，2026-12-19 暂定最终版） | [登记](programmes/jin_shuxian_sp/body_provisional_final_1219.json) · [3D 回放](programmes/jin_shuxian_sp/START_LATEST_3D.cmd) |
| Nayeon Ko | `75bd2c0d8bdb`（`v4_source_review_1217b`，2026-12-17 暂定最终版） | [登记](programmes/nayeon_ko_sp/body_provisional_final_1217b.json) · [3D 回放](programmes/nayeon_ko_sp/START_LATEST_3D.cmd) |
| Chen Xi Jin | `ebb16917d38c`（`v4_source_review_1217`，2026-12-17 暂定最终版） | [登记](programmes/chen_xi_jin_sp/body_provisional_final_1217b.json) · [3D 回放](programmes/chen_xi_jin_sp/START_LATEST_3D.cmd) |
| Stefania GLADKI | `d85468f84b52`（`v4_source_review_1217`，2026-12-17 暂定最终版） | [登记](programmes/stefania_gladki_sp/body_provisional_final_1217b.json) · [3D 回放](programmes/stefania_gladki_sp/START_LATEST_3D.cmd) |
| Inga GURGENIDZE | `67486bda960d`（`v4_clearance_1218_p3`，2026-12-18 暂定最终版） | [登记](programmes/inga_gurgenidze_sp/body_provisional_final_1218.json) · [3D 回放](programmes/inga_gurgenidze_sp/START_LATEST_3D.cmd) |
| Jessica JURKA | `dd52a2d9bc46`（`v4_clearance_1218_p3`，2026-12-18 暂定最终版） | [登记](programmes/jessica_jurka_sp/body_provisional_final_1218.json) · [3D 回放](programmes/jessica_jurka_sp/START_LATEST_3D.cmd) |

连续人体与随踝运动的刚性 `SkateBinding` 公共状态及回放接口见[公共人体与鞋刀拟合架构](../../docs/REBUILD.md#body-skate-fit)。

## Stefania GLADKI 短节目

2026 年 12 月 1 日指定第 99 轮为 Gladki 短节目的网格与相机参数暂定最终版（S02–S10，原片 00:32.440–03:25.740，共 8,666 帧）；2026 年 12 月 16 日指定 `e8d250ea6948`（`v4_local_b18_p0_fix`）为本节目人体与整鞋双刃轨迹暂定最终版（替换 2026-12-13 前版 `7ace9316c017`，对齐右下角计时起点 00:36.240–03:25.740，`PTS 463872..2633472`，共 8,476 帧）。节目使用同一冻结几何 `lane4_side_1118`。[网格与相机暂定最终版登记](programmes/stefania_gladki_sp/provisional_final_1201.json) · [逐镜头复核与完整回放](programmes/stefania_gladki_sp/review_joint99_1201.md) · [人体轨迹暂定最终版登记](programmes/stefania_gladki_sp/body_provisional_final_1216.json) · [1213 前版登记](programmes/stefania_gladki_sp/body_provisional_final_1213.json) · [3D 回放](programmes/stefania_gladki_sp/START_LATEST_3D.cmd)

## 2026-12-13 两节目冰面复核

共同场地继续用 `lane4_side_1118`。两套节目的冰面修订参数单独登记为 [Inga ice_1213](programmes/inga_gurgenidze_sp/grid_ice_1213.json) 和 [Jurka ice_1213](programmes/jessica_jurka_sp/grid_ice_1213.json)。这两套参数改善了浅角度冰线和副机 R3，副机 R2 和部分广告仍有退步。通用工作版保留 Inga 的 `joint_1213g` 与 Jurka 的 `fit_1213d`。[公共流程](../../docs/PTZ_RECONSTRUCTION.md) · [Inga 原片对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/ice_1213/compare/index.html>) · [Jurka 原片对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/ice_1213/compare/index.html>)

副机位两圈同时能读到左右弧尖的 25 帧里，R2 和 R3 的投影中点都需要向相反方向移动。各圈投影偏宽，中点间距却偏小。固定前版相机、试移 R3 圆心（场地 x 方向 +5.5 厘米、y 方向 +8.5 厘米）时，副机外缘 P95 分别从 9.58、5.87 降至 5.36、3.07 像素，主机却从 1.57、1.87 升至 2.81、3.55 像素。同次试算还缩小了内圈半径 2.5 厘米，外缘不随内圈半径改变。下一步需把副机安装参数、同帧邻圈间距与各圈实测宽度联合核对，连同相接的冰线一起检查。[Inga 试算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/inga_gurgenidze_sp/ice_1213/compare/geometry_probe.csv>) · [Jurka 试算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/programmes/jessica_jurka_sp/ice_1213/compare/geometry_probe.csv>)

## 2026-12-13 副机安装、圈距与冰线联合复核

保持 `lane4_side_1118` 及以上通用工作版。以下用两套 `ice_1213` 登记结果作基准，在独立目录比较 18 组局部假设，其中 5 组完整回放。覆盖 22 镜、17,373 个原始曝光、17,351 个镜内区间，当前 7,442,701 行与 Inga 历史 2,642,241 行全部参与。原片时基均为 1/12800。Inga S10 有 3 帧无本版读数，S01 的 PTS 472832–473088 无有效光流匹配，中点姿态已核算。

[原画和五组试算切换](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/parallax_1213/lane/index.html>) · [逐圈读数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/parallax_1213/lane/views_summary.csv>) · [分镜与分材料回放](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/parallax_1213/lane/replay.csv>) · [运行和复核方法](../../docs/PTZ_EXPERIMENT.md)

| 同帧水平间距绝对误差中位数，原片像素 | 帧数 | 登记版 | 只调相机 | 只调内半径 | 联合 | 加强其他机位 |
|---|---:|---:|---:|---:|---:|---:|
| 副机整圈，Inga S08 | 26 | 47.69 | 39.52 | 46.08 | 12.22 | 17.80 |
| 副机整圈，Jurka S03 | 7 | 39.12 | 32.90 | 38.34 | 11.97 | 16.07 |
| 副机整圈，合并 | 33 | 47.28 | 39.03 | 45.29 | 12.16 | 17.64 |
| 副机原先的左右弧尖 | 25 | 43.31 | 35.29 | 41.21 | 8.10 | 13.57 |
| 主机整圈，合并 | 68 | 2.88 | 2.41 | 2.90 | 3.84 | 2.16 |

两套原画共复读 868 个内圈，568 个通过图像检查，含 27 个参照圈。原弧尖与整圈的副机双圈样本重叠 18 帧。端机只有 31 个合格目标单圈。测量中点取横向极值的中点，宽度取全宽。部分试算使用整圈及同帧差作为补充观测，表内为同源误差。副机的 33 帧集中于两个短片段。

只动机座、入瞳、畸变及内参、读出时间时，副机整圈间距分别为 47.32、47.43、47.07、47.30 像素。两个节目共用绝对副机参数时为 49.15。只调内半径把副机单圈全宽误差从 16.33 降到 5.12，间距仍有 45.29。安装、尺度和圈距需要分开判断。Inga 在 02:56.720 和 02:57.040 的 R3 右尖用 [R25 原始横坐标](programmes/inga_gurgenidze_sp/grid_fit_r25_secondary.json) 另查，投影减实测由 −18.80、−17.96 变为联合版 −5.30、−5.34，加强版 −8.81、−8.88。

**保留加强其他机位版 `cross` 供复查。** 该方向把 R2 圆心移 (−1.40, −3.08) 厘米，内半径缩 2.81 厘米，R3 圆心移 (+3.83, +4.00) 厘米，内半径缩 0.89 厘米。两条后排道线的独立偏移参数变化 +1.99、−5.52 厘米，全套相接路径由场地生成器重建。外圈半径保持原值。这里只做了一步受限联合试算，实际改动还需多轮收敛并扛住其他机位的复核。

| 全量本版行 P95，原片像素 | Inga 登记版 → 加强版 | Jurka 登记版 → 加强版 |
|---|---:|---:|
| 全片 | 4.28 → 4.05 | 4.46 → 4.29 |
| 副机 R2 外圈 | 4.50 → 3.46 | 6.71 → 4.13 |
| 副机 R3 外圈 | 8.18 → 5.33 | 4.96 → 2.98 |
| 主机 R3 外圈 | 1.58 → 1.95 | 1.85 → 2.47 |
| 副机广告 | 3.97 → 4.27 | 4.07 → 3.90 |
| 有匹配区间的背景光流中位数取 P95 | 0.758 → 0.734 | 0.708 → 0.698 |

Inga 的 275 个历史交点反投距离中位数 6.82 → 6.48 厘米，最差仍为 92.40 厘米。Jurka 本版超过 10 像素的行数由 23,867 增至 24,244。主机 R3、Inga 副机广告和尾部误差仍需处理。

**连接线混读。** Inga S01 的 00:37.540 与 00:37.820 可见 F2–R2 连接线读点横排在靶心。用原图读宽和反投路径检查，新增 837 条穿过内圈白点的疑点，覆盖该镜该线 834 条超过 10 像素读数中的 824 条。该镜同线其余 4,135 行的 P95 从 6.35 降到 5.71。固定加强版场地与机头，把疑点权重再降至 5% 后为 5.86。Inga 和 Jurka 各新增 878、362 条疑点，Jurka 多数残差很小。保留[标记与原坐标](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/parallax_1213/lane/central.csv>)，维持原有默认权重。后续应在原画中利用邻域走向把色带、白点和细线分开，再联合优化共享场地。

## 2026-12-13　冰线与靶圈重新识别、两节目多轮联合优化

**使用决定**　保留共同场地 `lane4_side_1118` 和通用工作版 Inga `joint_1213g`、Jurka `fit_1213d`。本轮以两套 `ice_1213` 为基准。共享参数和各镜 PTZ 已另存为[第 7 轮候选](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/joint_1213/candidate.json>)。候选改善了双圈间距，同时主机 R3 局部轮廓与部分广告有退步。

[原片逐帧切换与退步案例](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/joint_1213/index.html>) · [每条剖面与绑定依据](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/joint_1213/identity.csv>) · [每轮分项](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/joint_1213/rounds.csv>) · [原片间距读数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/joint_1213/views_summary.csv>) · [全量回放](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/joint_1213/replay.csv>) · [复现步骤](../../docs/PTZ_EXPERIMENT.md)

先固定登记相机与场地，复查原片中 31,198 条可能混读的线剖面。24,448 条有双侧走向支持，369 条有同帧邻近剖面补充支持。按原中点和读宽改绑 24,817 条，Inga 12,687 条、Jurka 12,130 条。余下 2,037 条支持原线，4,344 条证据不足，均保留原绑定。原有 2,259 条穿心疑点中 2,246 条改绑。Jurka S03 余 3 条在画面边缘，S10 余 10 条在反光和浅角度区域。历史读数保持原始身份。

Inga S01 新增的 837 条穿心疑点，按旧线中点计误差中位数 18.17 像素，改用两侧边界均方根计为 1.71 像素，超过 10 像素的由 824 条降为 0。相机此时未动。第 7 轮同一组边界中位数 1.55 像素。原片可查 00:34.120、00:37.540 和 00:37.820。Jurka 的改绑读数中位数由原线 5.16 降至边界 1.27，联合后回升到 1.67。按全场主指标选择参数会掩盖这种回升。

反过来，固定最终场地和相机，再用旧线解释同一批 837 个中点，中位数仍有 19.21 像素，829 条超过 10 像素。只改相机无法解释这批读点。副机双圈间距在上一轮加强版为 17.80 和 16.07 像素，本轮继续改善。Jurka 本版读数 P95 使用相同材料计分时，上一轮为 4.226，本轮为 4.239。

| 指标，原片像素 | Inga 原绑定 | 只改材料 | 联合 | Jurka 原绑定 | 只改材料 | 联合 |
|---|---:|---:|---:|---:|---:|---:|
| 本版全部读数 P95 | 4.284 | 4.255 | 4.016 | 4.457 | 4.396 | 4.239 |
| 未改绑读数 P95 | 4.237 | 4.237 | 4.002 | 4.396 | 4.396 | 4.239 |
| 副机整圈间距中位数 | 47.69 | 47.69 | 11.91 | 39.12 | 39.12 | 12.18 |
| 主机整圈间距中位数 | 1.72 | 1.72 | 0.92 | 4.67 | 4.67 | 2.82 |
| 副机 R2 外缘 P95 | 4.50 | 4.50 | 3.38 | 6.71 | 6.71 | 4.18 |
| 副机 R3 外缘 P95 | 8.18 | 8.18 | 4.94 | 4.96 | 4.96 | 2.69 |
| 主机 R3 外缘 P95 | 1.58 | 1.58 | 2.13 | 1.85 | 1.85 | 2.51 |
| 副机广告 P95 | 3.97 | 3.97 | 4.54 | 4.07 | 4.07 | 3.82 |
| 有支持的帧间背景光流中位数取 P95 | 0.758 | 0.758 | 0.730 | 0.708 | 0.708 | 0.704 |
| 本版超过 10 像素的行数 | 20,512 | 18,399 | 18,285 | 23,867 | 23,172 | 23,826 |

两节目共用一套场地，R2 圆心改变 (−1.67, −3.28) 厘米，三档半径改变 (−2.77, +0.66, −1.27) 厘米。R3 圆心改变 (+4.44, +4.77) 厘米，半径改变 (−0.97, −0.29, +0.25) 厘米。两条后排道线的独立参数改变 +1.99 和 −5.62 厘米。第 7 轮代价相对下降 0.0046%。[固定相机进行 11 组双圈平移](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/joint_1213/common_shift.csv>)，两轴各移 −2 厘米可使两节目主机 R3 外缘 P95 回到 1.62 和 1.88，但 Inga 副机 R2 内缘由 4.01 升到 8.82。保留原候选。

22 镜共 10,084,942 条现版与历史行全部参与。按原片 1/12800 时基复核 17,373 个曝光、17,351 个镜内区间，17,350 个区间有背景匹配。Inga S10 的 PTS 2608128、2609152、2610176 缺本版读点，S01 的 472832–473088 仅有模型中点。副机的双圈整圈读数仍限于 Inga S08 的 26 帧与 Jurka S03 的 7 帧。两组合计间距误差中位数从 47.28 降到 11.92 像素，弧尖法的 25 帧从 43.31 降到 7.77。Inga 历史 275 个冰面交点反投中位数由 6.82 降至 6.30 厘米，最大仍有 92.31 厘米。

[局部退步检查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/joint_1213/regressions.csv>) 在 284 个时刻筛出 499 个同路径、同方向的读数组。副机 Ad3 涉及 Inga 02:48.760–02:57.660 间的 84 帧和 Jurka 01:00.520–01:01.280 间的 8 帧。02:56.160 和 01:00.680 的竖边误差中位数分别从 1.81 升至 11.99、0.39 升至 8.26 像素。建议先核查快速横摇时的竖边与背景运动，再处理主机 R3 与副机间距的取舍。

## 快速横摇竖边、主机 R3 与副机双圈

**保留原使用版本。** 共同场地仍为 `lane4_side_1118`，通用工作版仍为 Inga `joint_1213g`、Jurka `fit_1213d`。新参数是双节目共用场地的复核候选。表内“上轮”为 `joint_1213` 第 7 轮，两轮都沿用 `ice_1213` 的原片登记和相同的 24,817 条材料改绑。

[原片与九套参数对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/balance_1213/index.html>) · [候选参数索引](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/balance_1213/candidate.json>) · [复现步骤](../../docs/PTZ_EXPERIMENT.md) · [整圈与弧尖](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/balance_1213/views_summary.csv>) · [分镜复投](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/balance_1213/replay.csv>) · [逐曝光与帧间结果](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/balance_1213/exposures.csv>)

| 原画像素，误差越小越好 | Inga 上轮 | Inga 候选 | Jurka 上轮 | Jurka 候选 |
|---|---:|---:|---:|---:|
| 副机快速横摇竖边中心 P95 | 21.23 | 6.85 | 10.67 | 7.97 |
| 同一批过渡的半高位置 P95 | 18.32 | 7.25 | 11.35 | 6.28 |
| 副机快速横摇原广告横向 P95 | 14.01 | 12.97 | 14.15 | 11.90 |
| 副机快速横摇冰面 P95 | 5.60 | 6.03 | 5.75 | 6.15 |
| 副机快速横摇帧间光流 P95 | 1.38 | 1.06 | 0.73 | 0.64 |
| 主机 R3 内圈 P95 | 2.89 | 2.60 | 2.55 | 2.37 |
| 主机 R3 中圈 P95 | 2.31 | 2.07 | 3.06 | 2.89 |
| 主机 R3 外圈 P95 | 2.13 | 1.85 | 2.51 | 2.25 |
| 副机同帧整圈间距中位数 | 11.91 | 7.00 | 12.18 | 8.84 |
| 副机同帧弧尖间距中位数 | 7.86 | 3.01 | 3.89 | 1.17 |
| 副机单圈中点横偏中位数 | 8.93 | 15.48 | 3.75 | 5.88 |
| 主机同帧整圈间距中位数 | 0.92 | 1.94 | 2.82 | 4.79 |
| 主机 R2 外圈 P95 | 2.20 | 2.64 | 2.05 | 3.05 |
| 副机 R3 外圈 P95 | 4.94 | 5.82 | 2.69 | 3.00 |
| 本版全部读数 P95 | 4.016 | 4.013 | 4.239 | 4.249 |
| 本版超过 10 像素的行数 | 18,285 | 18,416 | 23,826 | 23,651 |

### 横摇和画面边缘

复查 39,186 个竖边投影，13,414 个通过原片亮度检查，副机 1,748 个贡献 8,740 条补充扫描。副机原读出时间为 1.54 和 13.31 毫秒，逐节目斜率拟合得到 14.78 和 16.24 毫秒，试算采用同一副机 15.51 毫秒。仅改读出和 PTZ 时，快速横摇竖边中心 P95 为 15.99 和 10.41 像素。补充竖边读数和权重后为 7.17 和 9.35 像素。两个横摇方向都有改善。[逐镜时序](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/balance_1213/timing.csv>) · [逐条竖边](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/balance_1213/verticals.csv>) · [动静分项](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/balance_1213/motion.csv>)

[同一时刻的冰面与竖边](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/balance_1213/coincident.csv>) 在 Inga 的 320 个共同曝光中，257 帧竖边改善，67 帧两者都改善，62 帧竖边改善但冰面 P95 增加超过 1 像素。Jurka 对应为 447、420、100、24 帧。副机整圈间距只有 Inga S08 的 26 帧和 Jurka S03 的 7 帧，Jurka 集中在 01:00.660–01:00.680 与 01:01.020–01:01.100。间距改善时两个圈仍可能一起平移。

Inga S08 02:56.160 和 Jurka S03 01:00.680 的原广告竖边绝对误差中位数由 11.99、8.26 降至 7.14、2.79 像素。原片亮度过渡宽度约 26 和 28 像素，按 10% 与 90% 中心复读则由 4.71、16.41 降至 0.13、11.08 像素。Jurka 的绿色边依然偏向深色侧。两种读法的偏差不能用同一个水平平移解释。

### 局部代价和候选范围

三轮加强圈形、三轮综合保护和五轮加强单圈位置及间距分别收敛。强化位置和间距时副机整圈间距达到 2.25 和 6.90 像素，旧读点触发的退步达 785 和 1,709 组。最终限制 250,137 组原本贴合的局部材料，核对上轮 499 组告警，374 组绝对误差中位数下降。重新筛查从 Inga 391、Jurka 108 组变为 166、185 组，共 351 组，覆盖 328 个曝光。Jurka 的告警数量上升，尤其是 Ad2 和部分连接线。[各阶段退步](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/balance_1213/alerts.csv>) · [原位置复查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/balance_1213/previous.csv>) · [本轮完整告警](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/balance_1213/regressions.csv>) · [局部保护参数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/balance_1213/regions.json>)

[双窗口复读](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/balance_1213/edgecheck.csv>) 覆盖本轮 121 组广告直竖边告警，95 组可以稳定复读。81 组比上轮更接近亮度中心，73 组比登记更近，4 组比登记远至少 2 像素。其余 26 组保留待查。Jurka S07 01:58.840 的 Ad2 靠右边缘，原读点中位误差 7.21 像素，复读两窗为 0.85 和 1.00 像素。[四处明确退步的原画对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/balance_1213/edge_alerts.png>) 包含 Inga 01:59.560、03:16.260、03:16.460 和 Jurka 01:00.680，按登记、上轮与本轮依次列出。该小表只检查直竖边，未覆盖字形、冰线和圈边。

候选相对冻结值的 R2 圆心改变 (−3.39, −3.33) 厘米，半径改变 (−2.46, −0.16, −1.19) 厘米。R3 圆心改变 (+3.89, +4.84) 厘米，半径改变 (−0.79, −0.06, +0.25) 厘米。后排两条道线参数改变 +1.96 和 −5.54 厘米。覆盖 22 镜、17,373 次曝光、17,351 个镜内区间，原生时基 1/12800，7,442,701 条本版与 2,642,241 条历史观测和约束全量参与。17,350 个区间有背景光流支持。Inga 00:36.940–00:36.960 仅有模型中点，03:23.760、03:23.840、03:23.920 没有本版材料读点。

## 2026-12-13 副机冰面横移与原画复核

本轮候选 `shift_1213d` 固定上轮 `balance_1213` 的场地和副机 15.51 毫秒读出时间，重算 Inga S05、S08 与 Jurka S03、S07、S11 的相机。其余 17 镜的机头和连续 PTZ 保持上轮数值。继续使用冻结场地 `lane4_side_1118` 和通用工作版 Inga `joint_1213g`、Jurka `fit_1213d`，候选与上轮使用的场地相对冻结值有上节所列的厘米级差异。

[原片与三版对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/shift_1213d/index.html>) · [同帧局部原画、上轮、本轮](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/shift_1213d/paired_details.png>) · [候选参数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/shift_1213d/candidate.json>) · [逐曝光及帧间](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/shift_1213d/exposures.csv>) · [复现命令和判据](../../docs/PTZ_EXPERIMENT.md)

下表单位为原画像素，横偏、间距取绝对值中位数。登记列为 `ice_1213`。冰线按可复测剖面计，单圈按每个 R2、R3 内圈计，双圈按共同曝光计。

| 副机指标 | Inga 登记 | 上轮 | 本轮 | Jurka 登记 | 上轮 | 本轮 |
|---|---:|---:|---:|---:|---:|---:|
| 冰线横偏 | 2.52 | 5.34 | 1.61 | 8.66 | 17.36 | 4.86 |
| 冰线横偏 P95 | 9.59 | 11.75 | 5.44 | 12.51 | 23.55 | 9.90 |
| 单圈横偏 | 12.07 | 15.48 | 12.22 | 12.36 | 5.88 | 3.80 |
| 单圈横偏 P95 | 39.05 | 29.94 | 24.13 | 26.94 | 12.83 | 10.56 |
| 双圈共同横偏 | 13.53 | 19.29 | 15.70 | 6.46 | 3.41 | 2.75 |
| 双圈间距误差 | 47.69 | 7.00 | 6.63 | 39.12 | 8.84 | 7.95 |

[冰线横偏](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/shift_1213d/line_x.csv>) 的同一行投影交点在 Inga 可用 366/529 条、覆盖 S05 的 48 帧及 S08 的 84 帧，Jurka 可用 79/130 条、只覆盖 S07 的 35 帧。这 445 条按帧限制总权重并参加求解。另用两种窗口重读 234 个副机整圈，含 21 个对照圈。223 个读数一致，7 个有分歧，4 个证据不足。复测通过的 25、7 帧双圈共同横偏为 15.64、2.76 像素。[原始与复测整圈、弧尖](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/shift_1213d/lateral.csv>)

**同帧分歧。** [原画位置减投影位置](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/shift_1213d/synchronous.csv>) 在 Inga S08 的 02:56.920–02:57.420 共 26 帧、Jurka S03 的 01:00.660–01:00.680 和 01:01.020–01:01.100 共 7 帧可同时计算双圈与 Ad3 的横偏。每帧的两个方向都相反。Inga 双圈 +15.70、竖边 −2.33，Jurka 双圈 +2.75、竖边 −7.00。逐帧相减后的中位数分别为 +18.04、+9.75。同期没有可用的冰线横坐标，不能用别的时段补证。Inga S08 的双圈投影仍在实物左侧，整幅向右推会使同帧广告更偏右。

[同帧差值加权试算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/ice_shift_1213/differential.csv>) 使用探索期缓存的局部法方程求步，再用物理投影复查五镜。表中 −1 为本轮，0 为缓存对照，1 额外强调双圈与广告的相对偏差，2–4 再逐步加强间距和局部保护并放宽机头步幅。第 1 组将共同横偏降到 10.01 和 1.15，间距误差却升到 11.91 和 10.96。第 4 组 Inga 共同横偏 13.32，副机退步 107 组，且有冰线交点无法在原分支恢复，表中横偏用 `nan` 标明。保留本轮作对照候选。

**全片回放。** 两个节目 22 镜共 17,373 次原生曝光、17,351 个镜内区间，沿用上节的全量原始观测及历史记录、时基和缺测标记。副机快速横摇竖边 P95 分别从 6.85、7.97 降至 6.10、6.64，冰面从 6.03、6.15 降至 5.82、5.63。Inga 副机围挡 P95 从 3.04 升至 3.18，历史项从 5.18 升至 5.33。Jurka 副机背景运动 P95 从 0.57 升至 0.58。按原读数筛查的全片局部退步由 351 组降为 285 组，涉及 267 帧。Inga S08 却由 74 组升到 77 组，Jurka S11 由 18 组升到 22 组。[分项回放](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/shift_1213d/replay.csv>) · [按速度分组](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/shift_1213d/motion.csv>) · [各镜退步数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/shift_1213d/alerts.csv>)

**原画复查。** [冰面局部复读](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/shift_1213d/icecheck.csv>) 覆盖 3,035 组，两种窗口读数一致的有冰线 1,952/2,263、靶圈 398/550、球门区弧线 165/222。97 组有分歧，423 组证据不足。复读一致的组里，较上轮法向误差下降至少 2 像素的有 60 组，增加至少 2 像素的有 5 组，集中在 Inga S08 的 A1、R2 中心和 lane2。03:02.560 的 lane2 从 2.83 升至 6.07。[原画与投影局部](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/shift_1213d/ice_details.png>)

[连续高残差](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/shift_1213d/runs.csv>) 共 188 段，其中 143 段至少有 6 帧经复读仍达 6 像素。Jurka S09 的 lane4 在 02:14.560–02:17.300 有 134/138 帧达到阈值，Inga S07 的 F3–R3 连接线在 02:29.140–02:30.460 有 66/67 帧达到阈值。这两段都是原有的法向偏差。浅角度冰线、相交色带和遮挡处应再沿线核对实际材料。

## 2026-12-13　两节目景深相对偏差与材料混读

保留冻结场地 `lane4_side_1118`，日常工作版仍为 Inga `joint_1213g`、Jurka `fit_1213d`。本轮从 `shift_1213d` 起算，优先复核副机双圈和广告时可用 `depth_1213b/resolved` 的整套候选。它含一套共同场地和两节目全部机头、连续 PTZ，须配套载入。

[原片与三版对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/index.html>) · [同帧局部放大](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/paired_details.png>) · [本轮参数索引](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/candidate.json>) · [逐曝光与帧间](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/exposures.csv>) · [复现命令与材料判据](../../docs/PTZ_EXPERIMENT.md)

**同帧对照。** 沿用上节 Inga S08 的 26 个曝光和 Jurka S03 的 7 个曝光。每帧先算双圈平均横偏减 Ad3 竖边横偏，正值表示圈相对广告偏左。下表为绝对误差中位数，单位为原画像素。[逐帧有符号差](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/contrast.csv>) · [整圈及双窗口复读](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/lateral.csv>)

| 项目 | Inga 上轮 → 本轮 | Jurka 上轮 → 本轮 |
|---|---:|---:|
| 同帧双圈相对竖边 | 18.04 → 7.06 | 9.75 → 4.97 |
| 同帧双圈共同横移 | 15.70 → 5.51 | 2.75 → 1.99 |
| 同帧两圈间距 | 6.63 → 4.19 | 7.95 → 4.26 |
| 同帧广告竖边 | 2.33 → 1.55 | 7.00 → 5.11 |
| 全部副机完整单圈横偏 | 12.22 → 3.48 | 3.80 → 1.50 |
| 双窗重读的共同横移，25 / 7 帧 | 15.64 → 5.37 | 2.76 → 1.85 |

[线性分项试算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/models.csv>) 中，每种假设都重算 PTZ。仅 PTZ 时相对偏差为 18.11、11.36。分别加入口瞳为 17.93、11.40，镜头为 17.74、11.35，机座为 10.67、7.84，云台臂为 10.05、8.25，仅放开场地为 10.39、5.69。无局部保护的联合预测为 3.04、3.69。机位和场地可以解释更大部分偏差，两者仍有耦合。本轮固定读出时间，R2、R3 圆心相对上轮的增量分别约为 (+0.97,+0.28)、(+2.60,+1.45) 厘米。R3 两轴与部分半径已经触及本轮增量限制。

**局部保护。** 初次试算 `depth_1213` 在 Inga 的 13 处 A1 和 3 处 Ad3 复读中新增了至少 2 像素偏差。再给副机冰面和实测广告竖边加上相对上轮的恶化约束，按[同一批位置重查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/guard_review.csv>)，16 处最大新增偏差为 1.84 像素。S05 的 01:40.040 原来偏 4.49，初次试算偏 8.92，最终偏 6.09。[局部原画和前后投影](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/ice_details.png>)

**材料。** 沿线复查两套节目的原片。两套相机和两次复读均支持、且有相邻曝光佐证的 1,616 个读点改绑到 B1、B2、C 线或中圈。Inga 的 1,186 点在景深解、重算 PTZ 后原标签、最终新标签下分别偏 8.95、8.96、1.93 像素。Jurka 的 430 点分别偏 10.41、10.42、2.63 像素。每点保留原像素和可回查的原行号。[逐点证据](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/materials.csv>) · [逐段固定支持](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/material_runs.csv>)

- Inga S07 的 F3–R3 连接线在 02:28.680–02:30.460 有 86 帧复读仍超标，修订身份后降到 0 帧。相交处有多个点沿 B2 延伸。[02:30.300 的原画和两条路径](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/1923840_detail.png>)
- Jurka S09 的 lane4 在 02:14.560–02:17.300 仍有 134/138 帧超标。两个节目中反投位置中位数为 (−4.18,8.81)、(−4.24,8.82) 米，均在一片深色图案上。Inga 474 点和 Jurka 4,232 点仍按原线分别偏 9.03、9.82 像素，保留原绑定和 5% 正权重。[Inga](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/proof_02.png>) · [Jurka 02:16.040](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/1741312_detail.png>) · [不同视角的冰面反投](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_checks_1213/alt.jpg>)
- 原标签下逐镜重新筛查，持续高残差由上轮 143 段变为本轮 132 段。把景深阶段的 132 段固定下来复查，按新标签有 110 段仍超标，其中 Inga 66 段、Jurka 44 段。未建模疑点仍在统计内。剩余长段包括 Inga S03 的 lane2 横线、两节目左球门区弧线及 Jurka S04 的右球门线。

**全片。** 原始时基 1/12800，22 镜 17,373 个曝光、17,351 个镜内区间，全部 10,084,942 条本版和历史观测参与。沿用先前 24,817 个双侧剖面及 8,740 条副机竖边扫描。材料修订只重算受影响的 10 镜 PTZ。全片局部退步由 285 组降到 171 组，覆盖 170 帧。双窗复读一致的冰线 1,972 组、靶圈 408 组、弧线 165 组、竖边 72 组中，较上轮新增至少 2 像素偏差的为 0 组。副机冰线同一行可比数为 Inga 364 条、Jurka 79 条，Inga 另有上轮可求交的 2 条在新版失去交点。S01 的 PTS 472832–473088 仍无有效光流，S10 有 3 帧只有历史观测。[分项回放](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/replay.csv>) · [按运动速度](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/motion.csv>) · [全片退步](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/depth_1213b/resolved/regressions.csv>)

副机快速横摇竖边 P95 分别由 6.10、6.64 降至 5.89、6.12。主机 R3 外缘 P95 由 1.85、2.25 升至 1.97、2.45，副机围挡由 3.18、3.21 升至 3.39、3.35，副机整幅广告由 3.67、3.50 升至 3.69、3.78。Jurka 全片本版超过 10 像素的行数从 23,443 增至 23,704。后续优先复核主机 R3 外缘、围挡与广告各自的投影，以及跨机位可见的未建模图案。

## 2026-12-13　主机 R3、副机景深与跨节目暗纹

两节目联合复核优先使用 `match_1213c/resolved`。共同场地的 12 个增量和实际几何数值与 `depth_1213b/resolved` 完全一致，机头和连续 PTZ 使用本轮配套解。日常冻结场地 `lane4_side_1118` 和 Inga `joint_1213g`、Jurka `fit_1213d` 登记保持原样。

[125 个原片时刻与三版投影](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/index.html>) · [配套参数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/candidate.json>) · [复现命令](../../docs/PTZ_EXPERIMENT.md) · [逐曝光与帧间](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/exposures.csv>) · [全片分项](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/replay.csv>)

### 主机和副机能否同时改善

固定上轮最终相机，分别撤销上轮的场地增量。只撤回两圈圆心，主机 R3 外缘 P95 降到 1.48、1.74 像素，副机双圈与 Ad3 竖边相对横偏的绝对值中位数升至 14.14、10.39 像素。只撤半径，副机为 7.07、4.95 像素。冲突主要来自圆心增量与机位投影的耦合。本轮保留共同场地，在原时钟下平衡机头和镜内 PTZ。[主机分项](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/arc_scores.csv>) · [副机逐帧回退试算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/side_rollback.csv>)

下表单位为原画像素。两列各自从 `depth_1213b/resolved` 到 `match_1213c/resolved`。双圈与竖边同帧的 Inga S08 共 26 帧，Jurka S03 共 7 帧。先算两圈横偏的平均值减竖边横偏，再取绝对值。33 帧相对偏差均下降。

| 指标 | Inga | Jurka |
|---|---:|---:|
| 主机 R3 外缘原始读点 P95 | 1.97 → 1.74 | 2.45 → 2.17 |
| 主机 R3 外缘双窗复读 P95 | 2.00 → 1.75 | 2.45 → 2.18 |
| 主机 R2 全圈 P95 | 2.75 → 2.63 | 3.55 → 3.19 |
| 副机双圈相对 Ad3 竖边中位数 | 7.06 → 6.17 | 4.97 → 4.76 |
| 副机双圈间距中位数 | 4.19 → 3.83 | 4.26 → 3.65 |
| 副机双圈间距双窗复读中位数 | 4.31 → 3.88 | 4.29 → 3.67 |
| 副机冰线横偏中位数 | 1.68 → 1.43 | 2.96 → 2.45 |
| 副机快速横摇竖边 P95 | 5.89 → 5.52 | 6.12 → 5.76 |
| 全片本版原标签 P95 | 3.98 → 3.94 | 4.23 → 4.18 |

复查主机两圈 448,009 条原始轮廓读数，426,207 条通过双窗。R3 外缘分别通过 65,918 / 68,559 和 81,390 / 85,510。按每帧至少 8 个稳定点比较，Inga 1,120 / 1,200 帧、Jurka 1,257 / 1,433 帧的复读 P95 下降，最大局部增加为 0.42、0.51 像素。[主机改善与退步的原画裁切](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/main_details.png>) · [逐帧读数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/arc_frames.csv>) · [同帧双圈和广告](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/paired_details.png>) · [逐帧相对偏差](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/contrast.csv>) · [横摇与慢镜](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/motion.csv>)

### lane4 邻近暗纹

上轮两节目都误读到的深色图案有两段可重复定位。按场地米制坐标，约从 (−5.64, 9.09) 到 (−5.09, 9.02)，以及从 (−4.65, 8.89) 到 (−3.71, 8.84)。中间没有足够证据的部分留空。图案作为独立的弱法向约束，原绑定保留 5% 正权重。新识别的邻线只用于复核。[实测折线与各节目支持](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/ridges.json>) · [全部通过与失败点](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/marks.csv>)

- 在 8,423 个候选中确认 6,829 个，其中全片扩查新增 2,209 个。Inga 497 点覆盖 74 个曝光，Jurka 6,332 点覆盖 762 个曝光。使用最终相机，原始像素到原绑定的中位距离分别为 9.22、10.49 像素，到另一节目单独估出的暗纹分别为 0.76、0.71 像素。两窗取较差一次的 P95 为 2.01、1.58 像素。另有 1,509 次在相邻位置读到浅线。保留 93 个未能归入暗纹模型的跨节目疑点。
- Inga S04 在 01:11.420–01:12.040 的 32 个高值曝光，Jurka S09 在 02:14.560–02:17.300 的 134 / 138 个高值曝光，按暗纹复核后均为 0。Jurka 该段 1,445 个读点在全部 138 帧都有支持。原标签的误差仍列在全片回放中。[Inga 01:11.420](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/mark_01.png>) · [Inga 01:12.020](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/mark_00.png>) · [Jurka 00:38.620](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/mark_02.png>) · [Jurka 02:16.040](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/mark_03.png>)
- 修正复核时误用上轮新绑定误差的问题。普通改绑共 1,674 点，Inga 1,205 点的中位误差从 8.96 降为 1.95 像素，Jurka 469 点从 10.27 降为 2.75 像素。Inga S07 的 F3–R3 连接线原有 86 帧高值，复核后继续为 0。[逐点原始与修订绑定](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/materials.csv>)

### 同批片段和全片新检

[固定上轮的 132 段](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/previous_runs.csv>)，以至少 6 次复读达到 6 像素为超标。上轮常规改绑后剩 110 段，本轮按常规改绑剩 108 段，加入暗纹后剩 92 段，Inga 66 → 63，Jurka 44 → 29。18 段改善中，暗纹解释 Inga 2 段和 Jurka 14 段。上轮已经解决的 22 段没有复发。

按本轮[圈边阶段的 138 个超标片段](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/material_runs.csv>)复核，重算 PTZ、改绑、加入暗纹后分别剩 137、113、97 段。另从[最终相机全片原标签](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/runs.csv>)重新检出 185 段，其中 137 段通过高值门槛，上轮同口径 132 段。仍需关注 Inga S03 的 lane2 横线、S09 左球门区和 Jurka S04 的右球门线、S06 左球门区。

### 选版与残差

第一版 `match_1213` 的副机广告和围挡都有退步。第二版 `match_1213b` 加强围挡和广告后，原标签全片持续高值增至 153 段。选用的 `match_1213c` 把额外约束限定在参与圈边比较的机位，同时保护两圈以外的冰面。22 镜的 17,373 个原生曝光、17,351 个镜内区间全部复投。时基 1/12800，7,442,701 条本版与 2,642,241 条历史观测，全量参与。Inga S01 的 PTS 472832–473088 没有有效背景光流，S10 有 3 帧只有历史观测。

- [局部退步](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/regressions.csv>)由 171 降至 146 组，覆盖 135 帧。双窗一致的冰线 1,891 组、靶圈 402 组、曲线 161 组、广告竖边 57 组中，相对上轮新增至少 2 像素偏差为 0 组。Jurka 01:00.680 的双圈相对广告从 10.56 降到 9.89 像素，偏差仍明显。Inga 01:40.040 的 A1 从 6.09 升到 6.45 像素。[原画与上轮问题定位](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/match_1213c/resolved/controls.png>) · [上轮 16 处原片复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/register_checks_1213/match_1213c_guards.csv>)
- 主机围挡 P95 分别从 2.74、3.07 升至 2.82、3.14，副机整圈 R3 分别从 3.99、2.46 升至 4.05、2.57。Inga 副机围挡从 3.39 升至 3.50，Jurka 副机广告从 3.78 升至 3.82。全片原标签本版超过 10 像素的读数仍由 18,131、23,704 增至 18,319、23,775。背景光流误差 P95 从 0.692、0.682 增至 0.710、0.695 像素。暂不替换登记参数。

## 副机景深、端机浅角度与球门区复核

选用 [oblique_1213d 双节目候选](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/resolved/candidate.json>) 继续实验。沿用 `match_1213c` 的场地和读出时间。登记几何仍为 `lane4_side_1118`，通用工作版仍为 Inga `joint_1213g` 和 Jurka `fit_1213d`。[原片与投影对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/resolved/index.html>) · [命令与取点方法](../../docs/PTZ_EXPERIMENT.md) · [逐曝光和帧间验收](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/resolved/exposures.csv>)

| 同一批原画，单位为像素 | Inga 上轮 | Inga 本轮 | Jurka 上轮 | Jurka 本轮 |
|---|---:|---:|---:|---:|
| 副机双圈相对广告竖边的绝对横偏中位数 | 6.17 | 5.16 | 4.76 | 4.08 |
| 副机双圈间距绝对误差中位数 | 3.83 | 3.65 | 3.65 | 3.22 |
| 副机快速横摇竖边 P95 | 5.52 | 5.30 | 5.76 | 5.16 |
| 端机全部冰面原标签 P95 | 7.40 | 7.10 | 6.25 | 6.14 |
| 端机快速横摇竖边 P95 | 7.14 | 5.91 | 6.02 | 5.53 |
| 主机 R3 外圈 P95 | 1.74 | 1.74 | 2.17 | 2.17 |
| 全片本版观测 P95 | 3.940 | 3.921 | 4.181 | 4.173 |
| 帧间背景光流 P95 | 0.710 | 0.669 | 0.695 | 0.686 |
| 模型帧间中点偏离 P95 | 0.202 | 0.204 | 0.184 | 0.185 |

- 22 镜 17,373 次曝光、17,351 个镜内区间，原片时基 1/12800，7,442,701 条本版与 2,642,241 条历史观测全部参与。17,350 个区间有背景匹配。Inga S01 PTS 472832–473088 仅有模型中点，S10 的 PTS 2608128、2609152、2610176 缺本版读点。Inga S08 两个横向交点失效，保留原始法向约束和行号。对照页 140 次曝光逐一核对原片解码。
- [同帧实测](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/resolved/contrast.csv>) 集中在 Inga S08 的 26 帧与 Jurka S03 的 7 帧。Inga 02:57.040 由 6.79 降到 5.97，Jurka 01:00.680 由 9.89 降到 8.65。保持共同场地，单放入瞳、镜头或只改云台均未同时达到两套节目的综合改善，见[局部线性试算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/models.csv>)。机头参数之间仍有耦合。[双圈与竖边原画局部](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/checks/paired_details.png>) · [早期问题原画复查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/checks/reference_checks.png>)
- [固定上轮的 138 段](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/resolved/previous_runs.csv>)，按材料改绑和相同暗纹计，至少 6 次曝光仍达 6 像素的从 97 降到 90 段。端机从 35 降到 29 段，高值曝光组从 492 降到 356。另按全片原标签重新筛查，持续高值由 137 降到 130 段。[局部退步](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/resolved/regressions.csv>) 从 146 降到 138 组。副机围挡 P95 在两节目分别由 3.50、3.32 升至 3.64、3.41，广告由 3.68、3.82 升至 3.74、4.01。Inga 历史行 P95 由 4.735 升至 4.799。
- [双窗复读的端机浅角度样本](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/resolved/paint_scores.csv>) 中，Inga 宽线 P95 从 8.08 降到 7.66，圈边从 5.98 升到 6.00。Jurka 宽线从 6.53 降到 6.42，圈边从 5.79 降到 5.68。球门线与球门区另按所有机位统计。
- [球门区颜色冲突与新读数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/resolved/goal_edges.csv>) 共 2,696 个原始点，全部保留 15% 系数。1,561 个可另读出半椭圆弧，1,135 个只有冲突证据。不能把蓝区内部暗谷计作球门线中点，也不能把闭合直边计作弧线。按原标签计，两套节目仍有 21 段球门区域的持续高值。Jurka 原球门线 P95 从 9.27 升至 9.49 像素。[逐段复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/resolved/fixed_paint.csv>)
- [蓝区原画、原标签与补测位置](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/checks/blue_check.png>)。两列投影共用本轮相机。Inga 的 83 个补测弧点中位误差 4.86，Jurka 的 1,478 个为 3.85。Jurka 01:22.980 六个旧点在蓝带上侧，五个新弧点在下侧，中位误差 1.9 像素。01:02.480 六个疑点均无法确认弧线，仍保留原标签。
- [原画和新旧投影局部对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/checks/shallow_check.png>) · [相同剖面的数值](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/checks/shallow_check.csv>)。Inga 01:40.040 的 A1 中位误差由 6.45 升至 8.53。01:00.240 的 F2 外圈由 4.54 升至 6.54，同一曝光的 A4 由 6.25 降至 4.78。01:02.520 的 A4 仍有 14.55 像素，红线与投影间隔清晰可见。
- [固定相机逐圈试移](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/oblique_1213d/checks/circle_replay_cm.csv>) 使用未改绑、未降权的原标签实测，按每圈每曝光分配权重，以 2 像素软阈值估计共同圆心和半径变化，再用三维圆重新投影。A1 的 X、Y 和半径分别试调 −2.59、−2.60、−0.27 厘米后，Inga 主机和副机 P95 由 5.24、8.26 降至 4.39、7.18，Jurka 由 6.36、6.07 降至 5.13、4.90。A4 试移改善两套端机，却使两套主机退步。F2 外圈试移也会拉坏 Inga 主机和 Jurka 副机。试移仅改变单条原语，未连带改动相邻线和同心圈，未写入候选。
- 第一版完整试算 `oblique_1213b` 帧间光流 P95 升至 0.746、0.739。加入实测运动约束的 `oblique_1213c` 把局部退步压到 118 组，Inga 圈距回到 3.97 像素。`oblique_1213d` 在代表点筛选时统一扫描方向与投影法线，并在材料修订时加强圈距保护，保留了两节目同帧横偏、圈距和背景运动的共同改善。

## A1 联合优化与 A4、F2 跨机位复核

[faceoff_1213e 联合候选](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/candidate.json>) 接续 `oblique_1213d/resolved`。后续实验应成套读取场地和相机。通用登记仍用 `lane4_side_1118`、Inga `joint_1213g` 和 Jurka `fit_1213d`。[原画与三版投影](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/index.html>) · [逐曝光读数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/faceoff_frames.csv>) · [全片复投](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/replay.csv>) · [运行方法](../../docs/PTZ_EXPERIMENT.md)

两节目共享 A1 圆心 X、Y 和半径，分别变化 **−1.020、−1.106、−0.063 厘米**。位移相对上轮，半径变化很小。其余场地原语与读出时间固定。每个节目按实际安装共享机头，各镜头单独优化连续 PTZ。全部 22 镜的 7,442,701 条本版、2,642,241 条历史观测参与，保留上轮的材料修订、补测和失败行。原片时基 1/12800，验收 17,373 次曝光和 17,351 个镜内区间。沿用 S01 单个无光流区间及 S10 三个仅有历史读点的曝光。8 个端机镜头没有 A1 约束，PTZ 控制点、机头和读点残差逐项不变。

以下按同一批可追溯到原始材料的 A1 法向读数统计，单位为原片像素。中列用联合解的场地配上轮相机。18,803 个原始点覆盖 1,265 个曝光，另有 14,955 个通过双窗复读的同源位置参与拟合。

| A1 原始点 | 上轮中位数 / P95 | 仅换场地 | 联合优化 |
|---|---:|---:|---:|
| Inga 主机 | 0.93 / 5.24 | 1.04 / 4.92 | 0.86 / 4.89 |
| Inga 副机 | 2.69 / 8.26 | 2.27 / 7.14 | 2.14 / 6.85 |
| Jurka 主机 | 1.18 / 6.36 | 1.41 / 5.82 | 1.17 / 5.78 |
| Jurka 副机 | 2.15 / 6.07 | 1.82 / 5.51 | 1.52 / 5.18 |

- 合并主副机后，Inga 的 A1 P95 从 7.46 降到 6.27，Jurka 从 6.14 降到 5.35。四组[双窗复读](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/faceoff.csv>)的中位数与 P95 均降低。[两处原画局部](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/checks/compare.png>) 按原片、上轮、本轮从左到右排列。Inga S05 01:40.040 的 7 个复读点从 8.53 降到 5.18，01:41.080 的 29 个点从 4.71 升到 5.53。红线仍有可见偏差。
- 两节目全片本版 P95 分别从 3.921、4.173 到 3.917、4.171。主机 R3 外圈 P95 从 1.738、2.173 升至 1.765、2.202。副机双圈相对广告的中位横偏从 5.158、4.076 升至 5.181、4.098，圈距从 3.654、3.220 到 3.660、3.221。背景光流 P95 从 0.6693、0.6857 到 0.6654、0.6859，模型中点偏离从 0.2041、0.1853 到 0.2041、0.1851。Jurka 本版超过 10 像素的读数从 23,976 增至 24,008。Inga 副机两项入瞳系数触及本轮增量限制，不能由此定出实际入瞳行程。
- 相对登记版的局部退步由 138 降到 133 组，[新增 3 组](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/checks/new_flags.csv>) 位于 Ad4 和 Ad21，相对上轮最多多出 0.042 像素。[全片重新检出的持续高值](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/runs.csv>) 从 130 增至 131 段。Inga S05 PTS 1280512–1282816 的 A1 十帧高值段退出，附近右球门线从 4 个高值曝光扩至 9 个，覆盖 PTS 1298688–1301248。

### 七套节目和整场回放中的 A4、F2

[原画、读数与方向配对](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/circles/index.html>) 使用本轮两套相机，另取 Okada Mei、Jin Shuxian、Chen Xi Jin、Nayeon Ko、Stefania Gladki 五套已登记相机。三机位共扫描 93 镜，44 镜有未遮挡的采样窗口。每 12 个原生曝光取一帧，按场地每 3° 复读。A4 与 F2 三圈在 1,005 个曝光得到 71,765 个双窗一致点，排除靶圈覆盖或邻线竞争后余 58,854 个，再按径向灵敏度筛出 57,200 个。额外节目只用于核查。两个页面的 69 张及 16 张原画均按 PTS 重新解码并核对像素。

- **混读能解释部分大偏差。** [分机位复读](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/circles/groups.csv>) 中，按覆盖和邻线筛选，主机 A4 从 4,028 点余 2,471 点，绝对偏差 P95 从 9.76 变成 4.76 像素。端机从 7.06 变成 5.75。样本发生变化，投影未变。Inga 01:02.520 的 A4 四个原始复读点仍有 14.55 像素偏差，最近的竞争标线也有 38 像素远。01:00.240 同帧的 A4 与 F2 外圈仍为 4.78、6.54 像素。
- **跨机位的差异仍在。** 以下为端机反投减主机反投，同节目同场地方向各至少两次曝光，单位为厘米。方向组之间可共用画面。[A4 径向差](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/circles/angles.csv>) 134/134 组为正，中位数 +10.09。本轮两套 59 组 +9.95，另五套 75 组 +10.96。只用同帧能看到 A4 和 F2 的 92 组为 +10.73。126 组集中在 315° 经 0° 到 90°，可见弧分布不均，不能直接按该数改半径。
- [F2 同曝光对径](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/circles/opposite.csv>) 先把相反方向的径向误差相加以抵消整圈平移。外圈直径差 83/87 组为正，中位数 +10.34，中圈 52/54 组为正，+9.02。七个节目各自的中位数均为正。改用梯度峰时分别为 +10.22、+8.48。反投角偏移限制到 3° 后外圈 21/21、中圈 14/14 组为正。外圈和中圈的可配对方向分布不同。另读[同向色带宽度](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/circles/spacing.csv>)，Inga 主机和端机相对模型分别为 +0.43、+1.25，Jurka 为 +0.16、+1.19。
- [邻圈对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/circles/controls.csv>) 中 F3 外圈 34/72 组为正，中位数 −0.35。限定到两圈都有的 5 个节目、23 个直径方向组，F2 外圈为 +8.14，F3 为 −1.11，15 组来自 Jurka。两圈可来自不同曝光。F3 中圈仍有 +5.83 的差异，F1 外圈缺少足够的对径观测。
- [整场女单短节目原片](<D:/CodexData/RinkSpace_Data/events/ankara_2026/media/originals/oxXu1avhrvs.mp4>) 按其自身时基 1/15360 定位人工确认的 F2、R2 连线 04:08:41.133 和 F2 外缘 04:09:59.383。整数 PTS 229188608、230390528。文件与两帧原生 RGB 的哈希均匹配。沿人工修订的上、下缘复读，分别有 283/467、453/465 个可见位置双窗一致，与人工点的绝对差中位数为 2.49、1.12 像素。[原片核对记录](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/circle_checks_1213/replay.json>)。这些相邻位置用于确认轮廓身份与取边偏差，不计入跨机位配对。
- [同一批径向差的模型比较](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/circles/models.csv>) 中，三条轮廓共同平移后，A4、F2 外圈和中圈的绝对差中位数分别为 12.90、4.70、3.52 厘米。允许随位置线性变化时降到 2.57、2.46、2.76 厘米。局部放大率、透视与色带取边仍然耦合。暂时固定 A4、F2 和其他场地。下一步用同曝光的邻近直线和不同景深的标记检验相机局部尺度，并以 F3 和人工确认的色带作对照。

## A4、F2 与相机的尺度检验和联合试算

建议保留安卡拉登记场地 `lane4_side_1118`、Inga `joint_1213g`、Jurka `fit_1213d`。本轮以上一阶段 `faceoff_1213e` 为基线，`circles_1213b` 是两套节目优先复核的联合候选。它改善主机和端机，但仍有主机方向误差、副机退步及端机 R2、R3 的代价。未替换通用参数。两版试算均保留完整原始读数和预先确定的材料身份。

[七套节目原画与相机试算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/scale/index.html>) · [保守版原画与三版投影](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/circles_1213b/index.html>) · [常规版对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/circles_1213a/index.html>) · [保守版参数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/circles_1213b/candidate.json>) · [运行说明](../../docs/PTZ_EXPERIMENT.md)

### 局部偏移、尺度与色带取边

在原来的七套节目 93 个镜头中，44 个镜头有可用窗口。保留 57,200 个圆弧及争球线点，按相同曝光增读 49,477 个附近直线点，另有 28,622 个围挡和 25,481 个广告锚点。主机、端机和副机均参与诊断。跨机位配对以节目及场地方向分组，每组要求主机和端机各至少两次曝光。

- [同曝光、同线、同站位](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/scale/band/lines.csv>)。同机位下对圆弧与近乎平行的线取反投偏差之差，比较两机位，法向最多相差 15°。同一条线至少三个公共站位。A4 在 4 米邻域有 4 套节目、22 个节目与角度组合，共 33 组角度与冰线配对，集中在接近场地 X 轴的方向。33 组同向偏移，30 组扣除邻线后绝对差变小，单侧径向差绝对值中位数由 12.22 降至 5.54 厘米。在 2 米邻域，F2 外圈覆盖七套节目，120 组中 113 组变小，中位数由 8.28 降至 2.45。中圈覆盖六套，54 组全部变小，由 6.30 降至 2.02。这里扣除的是同地段共享偏差，不能把这些数当成半径修订量。
- [同曝光线距](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/scale/parallel.csv>)。端机 86 个曝光中，外圈直径偏差中位数 +2.75 厘米，两侧纵线间距 +4.78，逐帧按比例扣除后 −0.35。主机 36 个曝光分别为 −5.96、−2.55、−5.79 厘米。三列分别取中位数。局部等比缩放在端机上能解释更多，主机仍有明显方向差。
- 由暗到亮取 35%、50%、65% 与梯度峰，F2 外圈的同曝光对径差依次为 +10.50、+10.34、+9.93、+10.22 厘米，中圈为 +8.07、+9.02、+9.33、+8.48。[同帧两端四条边](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/scale/band/pairs.csv>) 共有 922 次完整读数，只有 Inga 3 组、Jurka 7 组能在两机位重复配对。用外圈、中圈直径均值抵消色带两侧相反的取边偏差，四种读法仍为 +10.34、+10.02、+9.34、+10.01 厘米。该子集的色带宽度差中位数为 +2.86 厘米（50%）。
- [沿视线变化](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/scale/orientation_summary.csv>)。在角度覆盖足够的曝光中，自由拟合每帧的直径偏移及沿视线的方向项。主机外圈 50/55 帧方向项为负，中位数 −4.95%，七个节目各自的中位数均为负。中圈 54/54 帧为负，中位数 −7.48%，覆盖六个节目。端机分别为 −0.14%、−1.31%。改用 35% 至 65% 亮度，主机外圈从 −7.13% 变到 −3.27%，中圈从 −5.87% 变到 −10.13%，取边对两侧的影响方向相反。[邻圈复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/scale/band/controls.csv>) 中，F3 主机外圈 52 帧为 −1.74%，中圈 47 帧为 −6.03%。主机没有 F2 与 F3 同一曝光均有足够方向覆盖的样本。方向系数描述反投读数的形变，不能直接按比例把实体靶圈压成椭圆。

### 七套节目的机头试算

[逐项试算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/scale/comparison.csv>) 以现有参数为起点，按机位对七套节目施加同一物理增量。局部 PTZ 只作诊断，读出时间固定。下面列端机减主机的中位数，单位厘米。A4 为单侧径向差，F2 为同帧对径差。各行用相同的 134、87、54 个节目与方向组合。

| 允许变化的参数 | A4 | F2 外圈 | F2 中圈 |
|---|---:|---:|---:|
| 原有相机 | +10.09 | +10.34 | +9.02 |
| 局部 PTZ | +8.54 | +9.72 | +8.43 |
| PTZ 加畸变 | +8.53 | +9.55 | +8.54 |
| PTZ 与入瞳变化 | +8.47 | +9.70 | +8.37 |
| PTZ 加机位、转轴与偏置 | +5.54 | +8.32 | +8.47 |
| PTZ 加畸变、入瞳、主点与宽高比 | +7.96 | +9.32 | +8.56 |
| PTZ 加全部上述机头参数 | +5.94 | +7.69 | +8.12 |
| 每节目独立机头增量 | +6.71 | +8.42 | +8.70 |
| 共享机头并放松先验 | +3.89 | +6.71 | +7.84 |
| 共享机头并加入圆弧读数 | +4.81 | +7.17 | +7.91 |

- 除最后一行外，用直线、围挡和广告驱动相机，圆弧仅参与位移保护。全部机头联合变化后，这三类锚点的法向绝对误差 P95 由 5.40、4.95、5.60 降至 4.65、4.19、5.08 像素，F2 外圈和中圈却由 7.64、7.05 升至 7.80、7.21。端机宽高比增量碰到归一化下界，放松先验后外圈 P95 升到 8.28。加入圆弧后其像素残差改善，但跨机位直径分歧仍明显。
- 机位与转轴对 A4 的影响最明显。F2 同时存在可被邻线追踪的共同偏移、取边偏差和与视线相关的剩余差异。仅靠当前光学与机位模型无法消除全部分歧。上述试算无法唯一辨认某个镜头、场地或涂层参数是剩余差异的物理来源。

### 两套节目联合试算及原片复核

对 Inga、Jurka 的 22 镜使用同一套场地修订，机位参数在各节目各安装内共享。7,442,701 条主观测、2,642,241 条历史观测及 8,740 条补充竖边均入解，零留出。17,373 个曝光、17,351 个帧间区间全部还原，17,350 个区间有图像运动支持。保留 Inga S01 中 PTS 472832 至 473088 的模型插值标记及 S10 的三个仅有历史材料的曝光。下面统计 288,104 个未改绑且未降权的原始目标位置，另有 226,682 个通过筛选的同源双窗读数参与拟合。两者分开计数。

- [常规版](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/circles_1213a/fit.json>) 的 F2 圆心 X 到达 −3 厘米约束边界，端机 R2、R3 局部退步，新增 Jurka S08 02:04.480 的 F2 内圈和 S10 02:53.720 的 Ad4 警报。相对 A1 基线，Inga 原生代价增加约 342，Jurka 下降约 16,730。
- [保守版](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/circles_1213b/fit.json>) 复用同一批校验过的法方程，收紧场地、机头及连续 PTZ 先验。A4 的 X、Y、半径增量为 +0.10、−0.33、−0.06 厘米。F2 圆心增量 −2.47、+0.15 厘米，外圈和中圈半径 −0.74、−0.65 厘米。内圈半径不变并随圆心移动。F2 至 R2 连线随之联动，第二道的三条纵线和前横线端点变化小于 0.03 厘米。A1 和其他圆弧位置不变。两套原生代价分别下降约 7,779、16,081。相对登记版的区域退步清单与 A1 基线同为 112 个曝光、133 项，两处新增警报均未再触发。

| [同源法向绝对误差 P95，像素](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/circles_1213b/faceoff.csv>) | A1 基线 | 常规版 | 保守版 |
|---|---:|---:|---:|
| Inga A4 | 5.62 | 4.73 | 5.18 |
| Inga F2 外圈 | 4.36 | 3.82 | 3.94 |
| Inga F2 中圈 | 4.26 | 3.40 | 3.48 |
| Jurka A4 | 5.09 | 4.30 | 4.63 |
| Jurka F2 外圈 | 6.88 | 5.38 | 5.52 |
| Jurka F2 中圈 | 6.77 | 4.70 | 4.96 |

- [保守版全片](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/circles_1213b/replay.csv>) 的主观测 P95，Inga 3.917 → 3.887，Jurka 4.171 → 4.093。超过 10 像素的点各减少 15、850 个，超过 20 像素的点各变化 0、+2 个。除上表目标之外的主观测 P95，Inga 3.847 → 3.859，Jurka 4.034 → 4.042。Inga 历史观测 P95 从 4.799 升至 4.805。帧间背景运动 P95 由 0.665、0.686 变到 0.664、0.686 像素。
- 端机 R2、R3 的 P95 分别由 2.80、3.30 升到 2.86、3.55（Inga），由 4.12、3.25 升到 4.34、3.36（Jurka）。Jurka 副机 F2 外圈 3,310 个原始点的中位数由 0.77 降至 0.55，P95 从 2.03 升至 2.24。该机位中圈仅七点。
- [两套节目跨机位配对](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/circles_1213b/paired_summary.csv>)。同角度的绝对差中位数，A4 59 组从 9.95 降至 9.43 厘米，F2 外圈直径 32 组从 10.46 降至 10.33，中圈直径 23 组从 9.30 降至 9.06。全片读点变好，主机与端机对直径的判断仍有约 10 厘米分歧。
- [其他五套节目固定原相机](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/circles_1213b/transfer/fixed_camera.csv>)，在 36,791 个原画地址上重投相同角度和法线。端机 F2 外圈和中圈 P95 分别由 9.50、8.86 降至 7.87、7.17。主机内圈由 2.95 升至 3.36，副机外圈和中圈由 6.86、6.75 升至 7.40、7.37。这五套只作复投，没有重拟合轨迹。

[原画、上轮和保守版局部](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/circles_1213b/checks/evidence.png>) 从左到右对照。[逐曝光明细](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/circles_1213b/faceoff_frames.csv>) 中，Inga S03 01:00.240 的 F2 外圈八个双窗读数偏差中位数由 6.54 降至 3.54 像素，同帧 A4 由 4.78 降至 4.51。01:02.520 的 A4 仍有清楚可见的偏离，四个复读点由 14.55 降至 13.88。该图另含 Jurka 01:31.480、01:48.720、02:09.760。[改善与局部差异](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/circles_1213b/checks/gain.png>) 中，Jurka 02:46.580 的 F2 外圈 15 个复读点由 5.50 降到 2.46。00:53.540 的原始点由 8.01 降至 5.44，八个复读点却由 1.12 升至 1.51。[局部退步复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/circles_1213b/checks/risks.png>) 包括两个新增警报发生的位置、Inga 主机和 Jurka 副机。三份审阅页的原画均从同一整数 PTS 重新解码核对。

下一步优先使用能跨机位辨认的直线交点、横线端点和围挡固定角点，独立测量沿视线与横向的局部投影比例。用这些观测检验 F2、F3 和邻线的共同偏移，重点复核副机外圈、主机内圈与 Inga 01:02.520，再决定是否调整通用场地。

## 冰面纵横投影比例与三处偏差的独立检验

2026-12-14。**保留登记几何 `lane4_side_1118` 和现有相机。** 本次单独检验直线测得的投影变化。A4 的跨机位分歧主要能随邻线平移消除，双轴缩放只解释了部分 F2 差异，还会增大 F3 外圈直径差。没有修改通用场地、七套节目的相机或上轮候选。Inga 和 Jurka 沿用 `faceoff_1213e` 作为诊断基线，其余五套使用各自登记解。

[七套节目原画与试算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/index.html>) · [测量方法和命令](../../docs/PTZ_EXPERIMENT.md#用直线独立测量局部纵横比例) · [测量记录](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/measured.json>) · [完整索引](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/result.json>)

### 先测直线

93 镜按每四次原始曝光统一取样，51 镜进入可见窗口，共 4,380 次曝光。每一帧都有同 PTS 的遮挡掩膜。用 189,748 个原画直线点测量，排除穿过目标圆心的直线、靶圈内部、竞争线和不稳定短段。A4、F2、F3 的圆弧误差没有参与这一步。场地线位、搜索窗口和既有机位仍来自项目模型。

- [单帧像素测量](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/plane.csv>) 用两向各至少两条已知直线拟合平面单应矩阵。先求原画像素与冰面线位之间的映射，再对照相机局部导数。纵向沿地面视线，横向垂直于它。555 次可解，201 次通过交错取点的重复性检查。主机 138 次覆盖七套，端机 63 次覆盖四套，副机 25 次可解但全部未通过。表中各列分别取中位数。逐帧差是原片纵横比相对相机预测的变化，模拟差用相机投出的同批理想直线复测。

| 机位 | 实测纵向 px/m | 实测横向 px/m | 实测纵横比 | 预测纵横比 | 逐帧差 | 模拟差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 主机 | 29.43 | 248.39 | 0.1191 | 0.1196 | −0.35% | −0.08% |
| 端机 | 23.84 | 320.67 | 0.0743 | 0.0767 | −3.29% | −0.30% |

- 端机 63 次里 Inga 占 52 次、Okada 占 9 次、Jurka 和 Chen Xi Jin 各 1 次。按同一曝光抵消模拟差后，端机纵横比差中位数约 −3.02%。[直线包围区域内](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/plane_pixels.csv>) 有 48 次端机曝光能检验 A4，208 个点绝对法向误差中位数由 4.54 降到 0.48 像素。主机 28 次、139 点从 0.56 增到 1.54。端机 F2、F3 外缘各只有一次曝光落入范围，且是不同帧。直接测量无法给出七套节目通用的端机缩放系数。
- [逐条直线的影响](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/plane_support.csv>) 显示，端机通过检查的 63 次曝光中，45 次来自 Inga S03 的 11 帧和 S07 的 34 帧，使用同一组五条线，纵横比偏差中位数 −3.44%。在相同位置只作敏感性分析，去掉 `ice.lane2:edge0` 后为 −3.96%，去掉 `ice.lane3:edge2` 后为 −3.17%。移除 `ice.B1:segment0`、`ice.lane2:F_transverse`、`ice.lane2:edge2` 中任何一条，该组全部缺少足够的双向线距。这三条线的位置和取读需要其他方向的观测来区分。两份交错取样共用相同直线身份，重复性检验无法发现整条线的系统误差。
- [扩展到更多角度](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/scales.csv>) 用冻结相机反投直线，每次曝光单独消去平移，每个节目与机位分别估计两轴比例。3,392 次曝光有双向约束，506 次还可以[单帧估计双轴](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/coverage.csv>)。跨曝光估计按节目等权的纵横比偏差中位数为主机 −0.39%、端机 −0.88%、副机 −0.03%。副机覆盖六套，单帧双轴估计仅 14 次。这种反投估计与上面逐帧的像素单应法有不同范围和假设。
- 两臂可见的直线推得 [4,010 个交点](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/junctions.csv>)、[1,148 段同线长度](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/segments.csv>)。主机 Y 向 803 段的长度绝对偏差中位数从 0.93% 降至 0.45%，X 向 171 段却从 1.22% 增至 1.65%。这些交点复用了线段读数，未增加拟合权重。

### 用冻结的直线结果预测三处轮廓

[主机与端机配对](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/pairs_summary.csv>) 要求同节目、同场地方向、每机位至少两次曝光。A4 用单侧径向误差，靶圈用同一曝光相反两侧的误差之和。先在各组内取端机与主机中位数之差，再统计绝对值的中位数。单位厘米，平移、等比和双轴均只用直线估计。每行各列共用观测。

| 轮廓 | 节目数 | 方向组 | 基线 | 仅平移 | 平移与等比 | 平移与双轴 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A4 | 7 | 149 | 9.82 | 2.12 | 2.95 | 2.55 |
| F2 外圈 | 7 | 115 | 9.58 | 9.31 | 6.20 | 6.83 |
| F2 中圈 | 7 | 39 | 10.25 | 10.37 | 8.68 | 9.10 |
| F3 外圈 | 5 | 83 | 3.33 | 3.25 | 4.23 | 4.28 |
| F3 中圈 | 3 | 39 | 7.26 | 6.91 | 6.41 | 6.12 |

- [两靶都能配到的同方向组](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/same_angles.csv>) 有 Inga、Jurka、Okada、Nayeon 共 43 组外圈。F2 从 6.50 降至 3.94 厘米，F3 从 2.60 升至 4.16。两靶同时改善 14 组，一好一坏 27 组，均退步 2 组。各自[缩到 9 米](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/same_near.csv>) 后剩三套 30 组，F2 从 7.36 降至 2.42，F3 从 2.11 升至 2.49。改用[场地长短轴](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/same_rink.csv>) 剩三套 33 组，F2 从 7.37 降至 4.78，F3 从 2.48 升至 4.07。
- 上述对径各自来自同一帧，两靶之间可以跨帧。若再要求[两靶同帧同方向](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/coincident.csv>)，没有同时满足主机、端机各重复两次的完整直径组。外圈单侧仍有六套 132 组，F2 从 7.00 降至 4.46，F3 从 12.60 降至 7.61 厘米。放宽为[单侧配对](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/single_summary.csv>) 时 F3 外圈覆盖七套，345 组从 12.03 降至 5.87。整体位置改善时仍能出现相反两侧间距退步。
- [同帧三处](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/triples.csv>) 共 745 次曝光，主机 551、端机 193、副机 1。每处至少三个双窗一致点。双轴试算后 112 帧三处的绝对像素误差中位数都下降，386 帧同时有一处下降超过 0.5 像素、另一处上升超过 0.5 像素。下表箭头列为基线到双轴试算的跨机位绝对差中位数，单位厘米。空缺表示没有足够的完整对径组。

| 节目 | A4 | F2 外圈 | F3 外圈 | 三处共现帧 | 全改善 | 有冲突 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Inga Gurgenidze | 9.51 → 2.40 | 9.99 → 5.66 | 2.17 → 3.71 | 259 | 28 | 201 |
| Jessica Jurka | 9.93 → 1.62 | 5.77 → 3.44 | 3.33 → 4.40 | 140 | 17 | 28 |
| Okada Mei | 12.32 → 2.45 | 7.24 → 8.25 | 5.53 → 4.88 | 24 | 16 | 4 |
| Jin Shuxian | 8.56 → 2.04 | 2.66 → 3.53 | — | 16 | 1 | 4 |
| Chen Xi Jin | 7.64 → 5.43 | 13.47 → 10.04 | — | 55 | 4 | 31 |
| Nayeon Ko | 9.32 → 2.73 | 7.63 → 5.92 | 2.89 → 3.27 | 215 | 39 | 94 |
| Stefania Gladki | 11.49 → 4.17 | 20.73 → 12.07 | 1.65 → 7.61 | 36 | 7 | 24 |

### 原画与残差

[新扫描](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/pixels.csv>) 保留 259,144 个合格点，其中 214,120 个具备共同试算支持。另行回放 [206,292 个历史点](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/archive.csv>)。25 组审阅图均按原片整数 PTS 重新解码，原画逐像素一致。

- [Inga S03 01:02.520](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/crops_0.png>) 的 A4 右弧模糊。新扫描的三个点没有覆盖旧版偏差最大的右侧，误差中位数从 2.13 降到 1.91 像素。右侧五个历史点从 13.62 降到 9.36，模型仍偏低。Inga S07 02:37.160 的 F3 外缘从 1.96 升至 7.63。
- [Jurka S10 02:46.580](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/crops_1.png>) 的 A4 新读点从 2.22 降至 0.50 像素，同帧 F2 外圈 12 个新点从 4.80 增至 7.78，15 个历史点也从 5.68 增至 8.62。其余局部对照包括 [Okada 和 Jin](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/crops_2.png>)、[Chen 和 Nayeon](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/crops_3.png>)、[Nayeon 和 Stefania](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/crops_4.png>)。
- 主机 F2 内圈的新读点中位数从 0.64 增到 1.26 像素。副机 F2 外圈从 2.24 降到 1.95，F3 外圈从 3.18 降到 2.09，但[副机对主机](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/secondary.csv>) 的完整对径只有两套 19 组和一套 9 组。A4 新扫描整体中位数从 1.85 降到 1.64，P95 却从 5.16 增到 6.89。A4 历史点中位数从 1.75 增到 2.67，P95 从 7.42 增到 11.85。
- [广告角点](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/faceoff_1213e/metric/step4/metric/F3/corners.csv>) 的两条边独立取读后求交，6,994 个角点中 5,910 个可作外推对照。保持角点高度不变，直接套用冰面水平修正会把主机误差中位数从 1.73 推到 3.69、端机从 1.81 推到 10.11 像素。只看 19 米内，端机仍从 2.83 升至 6.28。该试验只检验冰面映射的适用范围。真实相机调整需要重新投影各高度的三维标记。

下一步优先核对 B1、第二道前横线和第二道外侧纵线。用其他节目或整场回放中能看到另一条横线的镜头分离线位与视角效应。把历史高残差但新扫描漏读的弧段纳入原画复核，保留同帧三处和广告角点约束。

## Inga GURGENIDZE 短节目

2026 年 12 月 18 日指定 `grid_auto_1218_r1`（[`camera_auto_1218_r1.npz`](programmes/inga_gurgenidze_sp/camera_auto_1218_r1.npz)，`f4fcdb21be7d`）为 Inga GURGENIDZE 短节目网格与相机参数暂定最终版（S01–S10，原片 `00:30.800–03:24.800`，`8,701` 帧，沿用冻结场地 `lane4_side_1118` 并保留已知余差说明），并同步登记 `99b06b31fbec`（`v4_clearance_1218_p2`，对齐转播右下角计时器 `0:00.000 -> 2:48`，原片 `00:35.660–03:23.660`，`PTS 456448..2606848`，`8,401` 帧，`0.1 ms` 原生与网页插值净空核验通过）为全节目人体与整鞋双刃轨迹暂定最终版。[相机暂定最终版登记](programmes/inga_gurgenidze_sp/provisional_final_1218.json) · [人体轨迹暂定最终版登记](programmes/inga_gurgenidze_sp/body_provisional_final_1218.json) · [3D 回放](programmes/inga_gurgenidze_sp/START_LATEST_3D.cmd) · [1213g 对照登记](programmes/inga_gurgenidze_sp/grid_joint_1213g.json) · [独立重建、逐帧对照与残差](programmes/inga_gurgenidze_sp/README.md)

## Jessica JURKA 短节目

2026 年 12 月 18 日指定 `grid_auto_1218_r1`（[`camera_auto_1218_r1.npz`](programmes/jessica_jurka_sp/camera_auto_1218_r1.npz)，`7069ae54ea1b`）为 Jessica JURKA 短节目网格与相机参数暂定最终版（S01–S12，原片 `00:34.220–03:27.640`，`8,672` 帧，沿用冻结场地 `lane4_side_1118` 并保留已知余差说明），并同步登记 `2a86a5d91d0f`（`v4_clearance_1218_p2`，对齐转播右下角计时器 `0:00.000 -> 2:50`，原片 `00:34.940–03:24.820`，`PTS 447232..2621696`，`8,495` 帧，`0.1 ms` 原生与网页插值净空核验通过）为全节目人体与整鞋双刃轨迹暂定最终版。[相机暂定最终版登记](programmes/jessica_jurka_sp/provisional_final_1218.json) · [人体轨迹暂定最终版登记](programmes/jessica_jurka_sp/body_provisional_final_1218.json) · [3D 回放](programmes/jessica_jurka_sp/START_LATEST_3D.cmd) · [1213d 对照登记](programmes/jessica_jurka_sp/grid_fit_1213d.json) · [逐镜头时间、回归检查与剩余偏差](programmes/jessica_jurka_sp/README.md)

## 女单自由滑前四名

四套节目已按 1080p50 单节目原片分镜，并逐镜对齐全场回放。Stefania GLADKI 的 13 镜机位已于 2026-12-17 由用户确认，已完成自动重建工作版及独立验收。金书贤的 16 镜和冈田芽衣的 S01–S14 已确认。按用户指定，冈田芽衣 S15 的 12 帧教练画面不参与相机拟合。Elisabeth DIBBERN 的 17 镜待确认。

| 自由滑名次 | 节目与逐镜检查表 | 镜头数 |
|---:|---|---:|
| 1 | [冈田芽衣](programmes/okada_mei_fs/README.md) · [相机暂定最终版 geometry07](programmes/okada_mei_fs/provisional_final_1219.json) | 15（拟合 14） |
| 2 | [金书贤](programmes/jin_shuxian_fs/README.md) · [相机暂定最终版 refine06](programmes/jin_shuxian_fs/provisional_final_1220.json) | 16 |
| 3 | [Stefania GLADKI](programmes/stefania_gladki_fs/README.md) · [相机暂定最终版 refine03](programmes/stefania_gladki_fs/provisional_final_1219.json) | 13 |
| 4 | [Elisabeth DIBBERN](programmes/elisabeth_dibbern_fs/README.md) | 17 |

## 来源与历史

- [赛事清单](manifest.json)、[机位与几何约束](model_constraints/)和[源观测包](observations/source_packets/)记录来源及人工确认范围。
- 前次暂定版见 [2026-11-17](scene/provisional_final_1117.json)与 [2026-11-13](scene/provisional_final_1113.json)。密集观测与稀疏失败对照见 [joint_dense_1118](scene/joint_dense_1118.json)和 [joint_free_1117](scene/joint_free_1117.json)。
- 本赛事结果按[验证说明](../../docs/VALIDATION.md)解释。

## 2026-12-14 低机位长焦冰线候选

复测范围由 [ptz_grazing.json](ptz_grazing.json) 定义，使用 [联合求解入口](../../docs/PTZ_EXPERIMENT.md#低机位长焦下的冰线复测与联合求解)。数据盘相对目录为 `events/ankara_2026/qa/line_controls_1214/grazing/4835a53b3403`。先打开 `index.html` 查看 Inga S08、S03 和 Jurka S05 的原画与同帧投影，逐项数据见 `report.md` 和 `relative.csv`。

七套节目共 93 镜。相对围挡上沿持续偏差达 4 像素的区段由工作版 353 段降至 36 段。与上次联合试算 `inkAC` 相比，仍有 14 镜原观测 P95 增大。保留现有登记及两套工作版，候选仅配套读取 `parameters` 下的场地、机位响应和连续参数。

### 七套节目复核与共同参数决定

[第二轮配置](ptz_grazing_profile.json) 的数据盘相对目录为 `events/ankara_2026/qa/line_controls_1214/grazing/a4377b205800`。沿用 `lane4_side_1118` 的正式登记和原有工作版。本轮仅用作联合试验和原画复核。运行与读取方式见[复测宽色带、整词和共同标线参数](../../docs/PTZ_EXPERIMENT.md#复测宽色带整词和共同标线参数)。

上轮至本轮，七套节目原观测 P95 从 4.425 降至 4.169 像素，持续偏差从 36 段降至 4 段，93 镜中 6 镜的原观测 P95 增大。Jin Shuxian 副机 S06 的 B2 改善，主机 S08 的 B2 带心复测 P95 由 4.16 升至 5.22 像素。保留 S22 受保护的 B1 原读点，待查材料身份。数据目录的 `report.md` 记录裁决依据，`index.html` 提供原画与三套投影，`diagnostics/comparison.csv` 和 `materials.csv` 分别汇总节目及材料残差。

### 主机和低位机位的 B2 与旧观测复核

[跨机位配置](ptz_grazing_cross.json) 以上一轮 `a4377b205800` 为参考，先检验 B2 带心与倾斜，再检查旧点和其它冰面路径的竞争。数据盘相对目录为 `events/ankara_2026/qa/line_controls_1214/grazing/fe027bcbbafc`。配置、数据前提和重跑命令见[实验说明](../../docs/PTZ_EXPERIMENT.md#跨机位带心与旧材料复核)。

- 同一批 331,242 列上，七套节目均有改善。B2 逐列绝对残差 P95 从 2.609 降到 1.864 像素，倾斜 P95 从 3.927 降到 2.836 像素/千像素。端部倾斜改善很小，偏差超过 4 像素的列由 34 增至 49。
- 从 21,165 个高残差旧点中找到 1,894 个备选位置。投影 68 条冰面路径排除 234 个有竞争路径的点和 40 个失去邻点支持的点，保留 1,620 个替代位置。去重后增加 945 个复测约束。旧标签、原始权重和人工锁定保留。
- 不升级共同登记和节目工作版。全片原观测 P95 从 4.169 增至 4.177 像素，93 镜中 40 镜回退，其中 19 镜超过 0.1 像素。Jin Shuxian S20 的旧点成片靠近 B2 上侧，原观测和带心的趋势相反。Stefania S04 的 F2 远弧仍有两段持续偏差。复核入口为输出目录的 `report.md` 和 `index.html`，其中 `recheck.csv` 可回查每条旧记录，`diagnostics/reread_control.csv` 用同一批位置比较追加材料的作用。


### 旧观测与求解权重的对照试验

[置信度配置](ptz_grazing_trust.json) 沿用 `fe027bcbbafc` 的全部观测。按[实验说明](../../docs/PTZ_EXPERIMENT.md#依据旧点的原画复核结果调整求解权重)执行，数据盘结果在 `events/ankara_2026/qa/line_controls_1214/grazing/8f564c92a5b0`。保留原有登记和工作版。

- 七套节目共 93 镜，59,727 个原生曝光，59,634 个镜头内间隔。22 镜的 450 个曝光发生精度调整。1,620 个材料冲突点、1,923 个偏侧点、250 个黄边疑点保留正权重。同帧 4,026 个有双边支持的靶圈点获得有上限的额外精度。
- 经原画法线复核的 1,885 个偏侧位置，带心 P95 从 1.903 降至 1.319 像素。Jin Shuxian S20 的 1,727 列 B2 从 1.604 降至 0.991。七套合计 331,242 列从 1.864 降至 1.862。全片原观测 P95 从 4.17656 变为 4.17659。
- S20 的 R1 中圈和广告仍有回退，Stefania S04 的两段 F2 远弧偏差仍在。对照见结果目录的 `report.md`、`index.html`、`weights.csv` 和 `weight_pixels.csv`。先看 S20 原片 02:24.260，PTS 1846528，再看 S08 原片 01:12.140，PTS 923392。


### 同帧 B2、R1 与广告整词

[同帧配方](ptz_grazing_arcs.json) 从 `8f564c92a5b0` 复测原片。运行方式见[同一曝光的带心、双边弧和广告](../../docs/PTZ_EXPERIMENT.md#同一曝光的带心双边弧和广告)。七套 93 镜的候选在数据盘 `events/ankara_2026/qa/line_controls_1214/grazing/2dc04a8f561d`。保留 `lane4_side_1118` 和现有工作版。

- 21 镜的 1,674 个曝光有 R1 同侧双边，46,650 个边缘的绝对误差 P95 从 3.506 降到 2.422 像素。四项同帧齐全的 495 个曝光覆盖五套节目，其中 488 个改善。远弧、近弧、B2 和广告四项离散度的均方根从 1.110 降到 0.825 像素，锁住 R1 重算其余参数得到 0.848。Chen Xi Jin 缺完整四项，Okada Mei 缺双边。
- 全片 B2 带心 P95 从 1.862 降到 1.857 像素，倾斜从每千像素 2.834 升到 2.851。Jin Shuxian S21 右侧蓝顶有回退。Ad7 和 Ad20 共用尺寸的试算改善 Ad20 但损害 Ad7 整词，保留广告原参数。
- 先看 `report.md`、`index.html` 的 Jin Shuxian S20 原片 02:26.280，再看 `diagnostics/paired/index.html` 的 S20 原片 02:26.220 和 S21 原片 02:27.180。逐曝光回退按 `arc_changes.csv` 的 `growth` 降序排列。


### R3 与连续相机联合复核

[配方](ptz_house.json)和[复算命令](../../docs/PTZ_EXPERIMENT.md#单个靶圈与连续-ptz-联合优化)对应数据盘 `events/ankara_2026/qa/house_1214`。保留 `lane4_side_1118` 和现有节目相机。候选只在该目录中与相机成对使用。

- Stefania `auto_1214c`、Inga `joint_1213g`、Jurka `fit_1213d` 联解 R3，得到 X 增加 5.02 厘米、Y 增加 7.59 厘米，标线表观高度降低 5.51 毫米。对 Okada Mei、Jin Shuxian、Chen Xi Jin 和 Nayeon Ko 固定同一改动再解相机。七套共 93 镜、59,727 次曝光、59,634 个镜内间隔，53 镜修正相机，40 镜沿用原轨迹。
- 18,671,498 个当前观测的 P95 从 5.018 降至 4.963 像素，Inga 另计 2,642,241 个旧档观测，从 4.819 降至 4.794。51 个有 R3 当前观测的镜头均改善其 R3 P95，主机 21 镜合计从 2.778 降至 2.205。5,352 个色带中心横向绝对误差中位数在主机从 1.661 降至 1.293，端机从 19.657 降至 3.520，副机从 26.491 降至 5.040。广告中位数从 0.891 增至 0.912。背景运动 P95 从 0.508 增至 0.510，133 个间隔无有效背景读数。
- `index.html` 可切换原画、旧投影、原画色带和候选。重点看 Jurka S10 原片 02:42.300 至 02:42.640 的 8 次整带读数，横差中位数从 5.05 增至 11.44 像素。Nayeon Ko 的 1,406 个 R3 高残差点中，466 个距登记边界超过 6 像素且距另一条边界不足 2 像素。见 `nearby.csv`，原标注未改。另留意 Chen Xi Jin S20 原片 03:18.100 起的帧间弯曲异常。复核页、原画样例和邻边筛查是本次附加材料，命令复算数值表和参数。


### R3 双边身份与端点复测

[边界配置](ptz_house_edges.json)和[复算方式](../../docs/PTZ_EXPERIMENT.md#双边身份与极扁靶圈复核)对应数据盘 `events/ankara_2026/qa/house_pair_1214`。本轮不升级 R3 正式登记。继续使用 `lane4_side_1118` 和原绑定，候选相机与标线改动成对保留。打开该目录的 `index.html` 可切换 10 个原片裁切、原投影、三套联解、七套联解与点位，首选 Nayeon Ko S04 原片 01:09.060、S07 原片 02:20.680 和 Jurka S10 原片 02:42.420。

- 自动双边观测中，Nayeon Ko 改判 254 个，另有 633 个冲突点保留原标签并降权。上轮 466 个疑点中分别改判 175 个、降权 142 个、维持原状 149 个。Chen Xi Jin 改判 4 个、降权 158 个。保留原始像素和历史评分。Nayeon Ko S07 在原始与修订标签下同时保护，七套联解的修订 P95 从 13.295 降至 13.271 像素。
- 端机 457 条极扁整带记录中有 94 条可复测双端，24 条通过上下切面检查并追加约束。Jurka S10 的 8 条中分别有 6 条、3 条通过两步检查。七套联解对这 6 条的横差绝对值中位数从 6.87 降至 1.76 像素，8 条原整带读数却从 5.05 增至 10.15。两种读法的差异见 `all_programmes/tips.csv`。
- 七套共 93 镜、59,727 次曝光和 59,634 个镜内间隔。两组候选的 R3 原标签与修订标签 P95 均在 51 个有观测的镜头改善。修订后 P95 从 4.104 降至三套联解的 2.574 或七套联解的 2.666 像素。三套联解位移为 X +5.02、Y +7.58 厘米，七套联解为 X +4.87、Y +6.73 厘米。标线表观高度分别降低 5.51、5.47 毫米。
- 七套联解在端点横差上占优，副机整带横差中位数则比三套联解高约 0.80 像素。Okada Mei S04 的纵向 P95 从 0.85 增至 1.61 像素。Nayeon Ko 仍有 1,204 个修订后的 R3 观测残差达到 8 像素。继续核查薄色带的实际可见宽度、遮挡和纵向偏差。结果以 `house_pair_1214` 为准，其中 `all_programmes` 存放七套联解。同期的 `house_edges_1214`、`house_refit_1214` 只记录方法试验与新增双重保护前的对照。

### R3 前后曝光互证与七套联解

继续使用现登记 `lane4_side_1118` 和各自原相机。[本轮配置](ptz_house_native.json)和[复算方式](../../docs/PTZ_EXPERIMENT.md#相邻曝光互证和极扁靶圈端点约束)对应数据盘 `events/ankara_2026/qa/house_native_1214`。该目录的 `index.html` 提供 15 个原画裁切，可叠加原投影、三套联解、七套联解和原画读点。原片时间均按整数 PTS 与时基 1/12800 还原。

- Nayeon Ko 的 6,256 个旧点保留原始坐标。改判 290 个，另有 758 个因冲突降权。补读 248 个新位置，七套联解的补读 P95 为 3.50 像素。原片 01:08.020 的 S04 可见穿过及靠近靶圈的细冰线，01:09.060 有内外圈混读。上一轮的 1,204 个高残差点在固定上一轮投影、只换判定时减少到 1,168 个，重新七套联解后为 1,169 个，其中 S04 占 784 个。这里的高残差指绝对值至少 8 像素。
- 连续相机与标线共同求解。七套 93 镜、59,727 次曝光、59,634 个镜内间隔，保留 18,671,498 个当前观测和 2,642,241 个旧档案观测。七套方案的 R3 位移为 X +4.881、Y +6.737 厘米，表观高度降低 5.478 毫米。与上一轮七套候选的平面差约 0.11 毫米。51 个有 R3 观测的镜头在原标签和修订标签下的 P95 均改善。修订标签总体 P95 从 4.102 降至三套方案的 2.573 或七套方案的 2.664 像素，上一轮七套为 2.666 像素。
- 极扁椭圆的 457 条记录中，同帧双端可读 94 条，24 条通过两个偏轴切面，另有 18 条通过前后曝光复核。相隔数帧的端点提供 16 组异侧组合量和 111 组同侧运动量。验收时对齐两端亮度，83 条可判，原投影与七套联解的绝对横差中位数为 11.00、3.55 像素。Jurka S10 的 7 条亮度复核反向退化，从 3.00 增至 5.53 像素。双端检查支持左移，亮度复核支持更小的幅度。Okada Mei S04 整带纵向 P95 从 0.85 增至 1.61 像素。Chen Xi Jin S20 仍有约 61.59 像素的模型帧间中点偏离。
- 本轮七套结果在 `all_programmes` 子目录。`edge_actions.csv`、`tips.csv`、`mirror.csv` 可回查判定、原画重读和未通过的亮度复测。`identity.csv` 为本次附加对照，记录上轮旧判定、上轮投影套新判定及本轮七套投影，三列依次为 `old`、`fixed`、`trial`。该对照、原片裁切和网页单独保存，标准命令复算求解与验收数据。

### R3 印刷轮廓、有效模糊与半径受控试验

**决定保留 `lane4_side_1118` 和各节目相机原绑定。** [本轮配置](ptz_house_print.json)及[复算方式](../../docs/PTZ_EXPERIMENT.md#原画色带扫描重建与半径受控联解)对应数据盘 `events/ankara_2026/qa/house_print_1214`，原画亮度拟合统计在同级 `house_optics_1214`。打开 `index.html` 可查看七套共 13 个原画裁切、各组投影、新旧坐标和 11 条原片亮度剖面。首选 Nayeon Ko S04 原片 01:09.420、Jurka S10 原片 02:42.640 和 Inga S08 原片 02:49.580。

- 5,352 次整带复测中两类模型均通过质量检查的有 5,317 次，其中 4,521 次允许色带对比度变化后亮度绝对残差中位数更小。旧模型内色带的 2,233 次测量中有 1,852 次开口参数贴近 −20% 下限。按合格样本逐镜等权，中央开口与内圈半宽之比约为原投影比例的 76.1%（26 镜），中间圈与外圈半宽之比约为 99.4%（45 镜）。端机缺少合格的中央开口读数。
- Nayeon Ko S04 从 240 次有外圈投影的曝光构建新列，在 228 次曝光留下 27,072 个去重实测点。双向移动搜索起点 2 像素后，22,812 个点两次都在 0.6 像素内复现。中央边缘仅有 636 个新点，分属两侧的数量为 615 和 21。原有 4,081 个点继续参与拟合，修订标签后独立计分。
- 以同一批观测在七套 93 镜上联合估计 R3 和连续 PTZ。固定半径、只放开中央、四条半径都放开三组的 R3 修订 P95 依次为 2.659、2.658、2.633 像素，现登记为 4.102。S04 新点相应为 3.726、3.721、3.499 像素，现登记为 5.421。三组的 S04 旧点 P95 仍有 16.848、17.017、16.767 像素。
- 只放开中央时估计半径缩小 3.68 厘米。修订过身份的 652,828 个 R3 原有观测中仅 872 个属于中央，来自三套节目。Inga S08 的 372 个中央旧点 P95 从固定半径的 3.99 增至 5.50 像素。四边全放开时由内至外分别缩小 3.90、1.95、0.54、0.24 厘米，Stefania S08 与 Okada Mei S04 广告 P95 较现登记分别增加 0.327、0.323 像素。Jurka S10 的复测支持小幅左移，七套全放开时镜像横差绝对中位数从 3.00 增至 6.06 像素。
- 父目录为固定半径，`radii_center` 为只放开中央，`all_programmes` 为四边全放开。`widths.csv` 按镜头拆分色带尺寸与投影误差，`radii.csv` 按圈边拆分旧坐标的修订残差。两表、原片裁切和交互页为本轮附加分析。标准命令重算观测、试验参数和验收表。

### R3 中央开口原片成对复测

**保留 `lane4_side_1118` 和七套节目相机原绑定。** [原画与分层投影](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/aperture/index.html>) · [复算方法](../../docs/PTZ_EXPERIMENT.md#中央开口成对复测与成像对照) · [逐节目复投](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/aperture/errors.csv>)。本轮不改相机、旧点或拟合权重。

- 七套 93 镜共 59,727 次曝光，22 镜的 2,700 次曝光留下 18,896 对稳定上下沿，37,792 个点中有 37,379 个去重后的新增地址，见 `aperture/verified.npz`。主机 2,198 次，副机 502 次。端机可尝试定位的 1,333 次曝光中，投影短轴直径中位数仅 5.90 像素，唯一一对初读未能在前后帧复现。
- Inga S08 的 372 个中央旧工作点都在上半弧。70 次曝光复测出 574 对稳定上下沿，1,045 个新地址。建议查看 02:49.840（PTS 2173952）和 02:49.620（PTS 2171136），后者 9 对候选的下沿均距连接线不足 2 像素。固定半径与只调整中央半径的复投中，稳定点 P95 从 5.58 降到 4.32 像素。旧点中横向距中心超过投影半轴 75% 的 63 点从 4.18 升至 6.99。
- 七套稳定点合计 P95 从 3.78 降至 3.44 像素。Jurka、Jin Shuxian、Chen Xi Jin 的下沿分别从 2.51、3.79、2.87 升至 3.45、4.96、3.79。三套在靠中间的列上，实测开口中点较投影低 1.47 至 2.00 像素。扣除同列红圈中点偏移还剩 0.84 至 1.46 像素。优先复查横向端点与竖向偏移，避免由半径承担两侧不对称的误差。
- 同帧独立蓝圈和开口四象限共同可用的 622 次曝光中，横纵比例中位数为 1.002 和 0.996。按节目等权、校正尺度后，固定登记半径的稳健亮度损失为 2.0457，只改额外模糊最低 1.9811，只改半径最低 1.8877，两者都改最低 1.8845。表观半径 18.23 与 19.14 厘米两档只差约 0.1%，严格光度筛选后 401 次曝光的顺序互换。Inga 仅 9 次通过完整光度覆盖，Nayeon Ko 仅 8 次。外圈已含镜头和冰面共同模糊，无法把增量独立归因于冰层，真实印刷半径继续待核实。
- 网页、原片裁切、`examples.json`、`end_frames.json`、`optical_frames.csv` 和 `chords.csv` 为本轮附加复核。半高分解只统计处在红色带横向半轴中央 ±17%、同曝光通过复测至少三列的 16,577 对上下沿。统一入口重算稳定读点、投影距离、成像参数和敏感性表。

### R3 中央开口纵向偏移、横向端点与连续 PTZ 联解

**本轮不升级 R3。继续用 `lane4_side_1118` 和七套现用相机。** [复算说明](../../docs/PTZ_EXPERIMENT.md#中央开口相对偏移横向端点与连续相机联解)和[原画复核页](D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/index.html)对应数据盘 `events/ankara_2026/qa/house_print_1214/opening_joint`。优先看 Inga S08 原片 02:49.840、02:50.080 和 Stefania S09 原片 02:53.380。

- 2,700 次曝光、18,896 对上下沿。原始开口中点相对红圈的纵向偏移绝对值 P95 为 1.95 像素。只用其他六套节目预测后为 1.27，结合本镜邻帧复查为 0.87，全量求解采用的校正为 0.88。主机原始带符号中位数 +1.02，副机 −0.12 像素。校正针对可见边缘的中点，保留原始读数与共同圆心。
- 两端亮度过半的位置可同帧复测 1,281 次。1,208 对推算端点通过成像敏感性检查，主机 1,137、副机 71、端机 0。两种亮度读法同时通过且纳入的只有 524 对。Inga S08 的 70 次稳定上下沿中，16 次双端可重读，只有 9 对纳入，均为单一读法，定权误差尺度中位数 15.38 像素。同曝光上下弧推得的表观半径减去左右端推得的表观半径，主机中位数 +3.63、副机 −0.44、Inga −5.87 厘米。339 次同帧独立蓝圈比例校正前后，该差值中位数为 +1.63 和 +1.69 厘米。
- 两组沿用 18,671,498 个工作观测和 2,642,241 个档案观测，加入 37,379 个去重原画点和 2,416 个推算横坐标。七套共 93 镜、59,727 次曝光、59,634 个镜内间隔，零留出。对照固定半径，R3 共同位移 X +4.921、Y +6.691 厘米，表观高度降低 5.381 毫米。候选只放开中央半径，由 22.784 缩至 17.401 厘米，X +4.892、Y +6.679 厘米，表观高度降低 5.366 毫米。两组各自恢复和验收连续相机。只加入校正上下沿、只加入左右推算端点的方程试验分别指向 19.00 和 16.13 厘米。
- 51 个有 R3 工作观测的镜头在两组下的原标签与修订标签 P95 均改善。原标签合并为现用 4.117、对照 2.663、候选 2.663 像素。缩圈使推算端点横差 P95 从对照的 33.04 降到 13.56，但 Inga 从 26.98 增到 35.44。原始上下沿合并从 3.76 增到 3.81，主机下沿从 3.10 增到 4.19，副机上沿从 3.33 增到 5.39。达到 8 像素的原画点从 0 增到 172，166 个来自副机，162 个已超出候选椭圆水平范围。Inga 两侧 63 个旧点法向 P95 从 4.18 增至 9.02，二维距离从 9.57 增至 31.65。Nayeon Ko S04 全部修订工作点仍有 795 个达到 8 像素。
- 固定对照组相机后扫描 13 档半径。21.5 厘米没有原画点超出水平范围，21.0 厘米有 6 个。20.0 厘米虽取得最低原画 P95 3.37 像素，仍有 80 个副机点越界。Jurka S10 的 7 条端机整带亮度复测横差绝对中位数从现用 3.00 增至两组的 5.43，Okada Mei S04 的整带纵向 P95 从 0.85 增至对照的 1.74 和候选的 1.64。下一步应分开核对副机单侧偏移与整带边缘的成像差。
- `support.csv` 按候选最大二维误差排序。两组共用原始地址，记录左右极值、越界点数和整数 PTS。网页、原片裁切、`examples.json`、`legacy*.csv`、`legacy_points.json`、`chords.csv` 和 `radius_check.csv` 为补充复核。补充表中的水平范围由 128 点拟合椭圆，正式越界表以原曲线左右极值为准。

### R3 副机单侧偏移与位置拆分验证

**保持 `lane4_side_1118` 与七套现用相机。** 共同位置与中央半径已经分开求解。优先保留固定半径、允许调整表观高度的共同位置作为研究候选，不登记新参数。见[原画与五组投影](D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/index.html)和[复算方法](../../docs/PTZ_EXPERIMENT.md#单侧偏移和共同位置独立验收)。

- 副机 502 次有效曝光中，同帧开口和红圈左右两侧都可读的 47 次来自 4 镜。扣除投影差，开口相对红圈 47 次均向左，中位差 14.55 像素。两种横摇方向分别有 13、34 次。主机 417 次的带符号中位数为 −1.37 像素。分轴复测在副机有 86 次稳定曝光，也都向左，中位差 16.33 像素，仅来自 Stefania 和 Nayeon Ko。两种读法有 32 次曝光重叠，且共用原片和红圈。47 次中的 42 次通过上轮端点准入，这个子集全部向左，中位差 14.24 像素。Inga S08 的 11 次双侧读数中位差 −31.25 像素，21 次可尝试的分轴测量全部敏感，20 次至少有一种设定出现横向中心或半径触限。
- 将副机推算的偏心量应用到主机，横差绝对中位数从 2.78 增至 7.76 像素。共同估计能把副机横差绝对中位数从 14.55 降至 3.49，却把副机纵差从 0.52 增至 0.82。暂不将偏心解释成印刷位置偏移。637 次有双边红圈参考且基本拟合合格的曝光中，606 次亮度梯度接近上限，严格稳定的仅 13 次。分轴读法有 475 次通过，表观半径横向 16.57、纵向 19.00 厘米。现有画面仍不能唯一分离真实印刷半径和模糊贡献。
- 比较现用、只调 PTZ、平面位置和 PTZ、再放开表观高度、再放开中央半径五组。七套 93 镜共 59,727 次曝光、59,634 个镜内间隔。R3 原标签 P95 依次为 4.117、3.756、2.981、2.663、2.663 像素。副机整带横差 P95 为 42.93、40.59、25.18、18.47、18.50。仅平移估计 X +3.346、Y +3.846 厘米，有 R3 观测的 51 镜中有 3 镜退化。放开表观高度后 X +4.921、Y +6.691 厘米，高度降低 5.381 毫米，51 镜均改善，但局部偏差仍存。
- Okada Mei S04 原片 01:07.920 可对照红圈与蓝圈。红圈上下沿中点纵差 P95 从 0.94 增至位置及高度组的 2.07，蓝圈内沿从 1.00 增至 2.04。106 次红色带整体中心纵差 P95 为现用 0.87、只替换场地 1.17、只替换相机 1.62、两者同时 2.02。Jurka S10 的 8 次整带横差 P95 对应为 9.75、18.13、9.78、18.16。6 次双端横差绝对中位数从 6.87 降至 1.68，7 次亮度对齐从 3.00 增至 5.43，追加对称切面检查仅 2 次两侧通过。
- 数据盘 `events/ankara_2026/qa/house_print_1214/opening_joint/separation` 保存结果。网页、原画裁切、`examples.json` 和 `witness.csv` 为补充复核。后者的主副机记录为相同列上实测弦中点减投影中点的逐曝光中位数，端机记录为两侧横截线实测中点横差。保留无效记录。

### 2026-12-14　R3 局部保护与端机两端复核

- 仍使用 `lane4_side_1118` 与七套现用相机。新试算在 `opening_joint/separation/local/joint`，四个半径不变，中央开口半径保留 22.784 厘米。相对工作版 X +4.915、Y +6.681 厘米，表观高度变化 −5.373 毫米。这个高度用于投影。试算相机只配套该候选。
- 七套 93 镜，59,727 次曝光、59,634 个镜内间隔和 59,501 个有背景流支持的间隔。18,671,498 条工作观测与 2,642,241 条历史观测全部参加。工作版、上轮固定半径位置候选、本轮局部保护的 R3 原标签 P95 依次为 4.117、2.663、2.659 px，复核标签依次为 4.102、2.656、2.652 px。51 个有 R3 的镜头均优于工作版。652,828 个原标签点中，误差至少 8 px 的由 6,157 减至 2,548。37,792 个开口原始点的二维 P95 由 3.832 降至 3.633 px。全片背景流 P95 由 0.5080 微增至 0.5102 px。
- Okada Mei S04，01:07.900 和 01:08.760 可对照。局部保护后 175 次红圈同列中点纵差 P95 从上轮 2.069 降至 0.684 px，工作版 0.940。蓝带内沿 2.036 降至 0.630，外沿 1.531 降至 0.450。整镜围挡、广告和其它冰线 P95 均优于工作版，局部窗口的围挡 P95 仍最多高出工作版 0.61 px。
- 端机共有 770 次曝光进入画内筛查，192 次能测两端，142 次用于联合求解。Jurka S10 通过准入的 47 次横差绝对中位数在工作版、上轮和本轮分别为 1.21、4.35、2.87 px。原有 8 次整带横差 P95 分别为 9.75、18.16、18.44 px。原先的整带候选筛选要求短半轴至少 10 px，漏掉后段的极扁投影。
- Jurka S10，02:43.640 至 02:44.280，33 次曝光中 32 次整带未被遮挡。对这 32 次用同一成像模型分别读取两端、中段、整带，相对工作版横移中位数依次 −0.37、−5.81、−4.44 px，本轮投影移动 −3.85 px。放开内外沿各自的对比度梯度和横移后，内沿减外沿的逐次中位差为 −3.93 px。Okada Mei S05 的 20 次无遮挡测量为 +1.23 px。暂不登记共同偏心。后段通过准入的 26 次双端横差绝对中位数由工作版 0.82 增至 3.44 px。
- 仍有 Jurka S10 四个端机窗口和 Inga S08 两个蓝带外缘窗口超过本次局部触发量。Inga 的两个窗口覆盖 02:57.020 至 02:57.380，试算修正会引入其它退化，沿用本轮常规联解。Nayeon Ko 原标签 R3 P95 仍为 17.562 px，复核标签 16.804 px。下一步可在固定场地与相机下对同一物理外缘比较分区亮度和横向模糊模型，再决定哪些读数可用来判定共同位置。
- 入口为 `ptz-experiment --stage house-local`，参数见 `docs/PTZ_EXPERIMENT.md`。数据盘 `events/ankara_2026/qa/house_print_1214/opening_joint/separation/local/index.html` 提供原片亮度裁切、投影和统计表。附加的 `visuals.json`、`address_check.csv`、`band_check.csv` 和网页用于本轮原画复核。


### 2026-12-15　R3 蓝带内外沿与跨机位预测

- 继续使用 `lane4_side_1118`、中央开口半径 22.784 cm 和七套现用相机。本轮固定相机测量蓝带的相对形状，未重解 PTZ，也未把诊断权重写入拟合。上轮局部保护联解保留为候选。
- 七套主机 3,039 次进入读边，703 次通过，来自 16 镜。固定外半径 186.225 cm，按节目等权反算内沿相对场地 X −0.552、Y −1.391 cm，内半径变化 −1.245 cm。现用带宽 63.560 cm，主机表观值 64.805 cm。改用半亮度或缩短弦线覆盖时为 65.123、65.455 cm。横纵轴分别估计的半径变化为 −0.147、−2.145 cm。副机 494 次进入读边，五套共 55 次通过，表观带宽 63.996 cm。主机每 15° 一个方位，21 个方位有跨节目实测，缺 150°、315°、330°。
- 在原片上按相同像素成对比较。调整内沿中心和带宽后，92 次主机抽样亮度损失下降 0.55%，55 次副机上升 0.17%。七套 14 镜的 192 次端机曝光中，51 次改善，整体上升 0.66%。单改中心、单改带宽和按方位改变分别上升 0.45%、0.35%、0.87%。分区亮度下 190 对通过，仍上升 0.51%。端机整窗无遮挡的 73 次来自三套节目，同时调中心和带宽后 21 次改善，整体上升 0.52%。
- Jurka S10，02:43.660 至 02:44.280，32 次无遮挡，七套主机预测内沿相对外沿向右 1.34 px，只用本节目主机预测向右 1.43 px。端机亮度拟合 32 次均向左，中位数 −4.92 px。错开采样列、增加横向模糊的中位数分别为 −4.85、−5.25 px。改变竖向模糊得到 −5.44 和 −4.62 px。省去相邻红圈为 −5.41 px。以主机预测合成亮度后省去红圈反算为 +1.52 px。分区亮度下有效 31 次为 −5.36 px。Okada Mei S05 的 20 次无遮挡则由 +4.21 变成 +0.66 px。192 次加密投影后，内外沿相对中心的椭圆近似误差最多 0.084 px。当前证据不足以把相对偏差归因于共同印刷偏心，冰层与镜头模糊仍混合在亮度读数中。
- 单独比较外沿。Jurka S10，02:47.400 至 02:47.660，连续 14 次的六种读法均显示工作版绝对横差中位数较小。放开内沿的常规整带拟合为工作版 0.44、上轮联解 3.86 px。Okada Mei S05 的 20 次无遮挡中，六种读法每次均支持上轮联解。整窗无遮挡并按现有双端容差与邻帧检查筛选后仅剩 16 次，全是 Jurka。放宽到 1.5 倍后有 41 次，16 次一致支持工作版，15 次一致支持上轮联解，10 次有分歧。保留各次读数和两档结果，不据此单独改权。
- [原片与分层对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/local/blue/index.html>)、[外沿逐曝光比较](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/local/blue/outer_check.csv>)。运行入口为 `ptz-experiment --stage house-blue --resume`，配置和复现方法见 [PTZ_EXPERIMENT.md](../../docs/PTZ_EXPERIMENT.md)。网页、`visuals.json` 和原片亮度裁切为本次复核附件。


### 2026-12-15　R3 外沿与周边材料独立核对

- 保留 `lane4_side_1118` 和七套现用相机。上轮局部保护候选仍保留。七套 14 个端机镜头、11 组不同参数、192 次双端可测曝光，核对 57,069 条原始记录。排除 R3、邻近区域和推算点等后有 47,900 条周边观测，原画信号检查子集 32,425 条。本次只作投影诊断，未重新联合求解或改变权重。
- 同一局部相机下固定其余材料，只改变 R3 位置。参考为逐次有效外沿读法的中位数，以下为横差绝对值中位数。Jurka S10，02:43.660 至 02:44.280 的 32 次，工作版 1.06 px、候选 5.17 px。02:47.400 至 02:47.660 的 14 次，工作版 0.88 px、候选 5.09 px。Okada Mei S05，01:17.300 至 01:17.580 和 01:18.100 至 01:18.180 的 20 次，工作版 8.03 px、候选 2.68 px。这 20 次的原有求解观测中没有 R3。
- Jurka 后段只靠其他冰面估计相机时，R3 右移中位数 10.74 px，临时撤去 lane1 后为 0.54 px。Okada 只靠其他冰面得到左移 10.51 px。其中有 F2 的 12 次为左移 11.46 px，撤去 F2 后变为右移 2.28 px。只靠围挡和广告时，Jurka 后段与 Okada 分别左移 0.72 和 0.23 px。单材料影响与误配分开记录。
- 从原画独立对齐 R3 后面的 Ad26，参考为 Jurka S10 PTS 2102784。按同一参考比较的双端中点相对差，Jurka 前段 32 次 +0.24 cm，后段 14 次 +0.57 cm，Okada 17 次 −3.11 cm。交换整套机位并用周边材料重估局部 PTZ 后依次 +0.49、+0.52、−3.41 cm。关闭逐行读出也未消除差异。相对差含参考图零点，不可作为绝对安装或印刷位置。
- 同一 Ad26 对齐下，Jurka 两段的 448 对原画中 349 对通过原窗双向检查，左右端位移差绝对中位数 7.53 cm。Jurka 前段、后段与 Okada 的 544、238 对中分别仅 120、38 对通过原窗。再要求两种窗口和水平平滑对照均通过、左右位移差各不超过 3 cm，仅剩 1、0 对。Okada 自身 136 对中有 119 对通过这套检查。配对共享曝光。当前证据不支持把极扁外沿的横移直接写进共同位置。
- 六种外沿读法和五种相机诊断组合一致支持现用位置的 20 次全在 Jurka，支持候选的 8 次全在 Okada。29 次分歧，119 次整窗不清，15 次缺原双端支持，1 次读数不全。保留两段为相反方向的回归检查。Nayeon Ko S06 横向条件极弱，数值试算中的大幅位移不采用。
- [原片、周边读点及相机对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/local/anchors/index.html>)、[逐曝光判定](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/local/anchors/evidence.csv>)。统一入口为 `ptz-experiment --stage house-anchors --resume`，详见 [复现说明](../../docs/PTZ_EXPERIMENT.md)。


### 2026-12-15　端机周边材料、R3 横向可靠性与共同缩步

**继续使用 `lane4_side_1118` 和七套现用相机。** 新候选保留在 [原片复核页](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/guarded/index.html>) 对应的 `guarded` 目录。推荐先看 Jurka S10 的 02:47.580，PTS 2145024，再看 Okada Mei S05 的 01:17.420，PTS 990976。可切换原图、现用、候选及表观高度试验。统一入口为 `house-support` 和 `house-step`，见[复算说明](../../docs/PTZ_EXPERIMENT.md#端机周边读点横向可靠性与共同步长)。

- 初筛 770 次端机曝光。周边冰面复测 102,180 条，85,548 条原片支持。直线和靶圈按物理路径分开处理。用共同误差项控制同一条边界的重复影响。192 次双端曝光中，原准入 142 次，33 次有同镜头相对移动支持，0 次满足跨节目绝对位置条件。旧版另外 457 个端机扁椭圆中心也调整了横向精度。历史和工作观测均保留。
- 全步方案 `support` 的 R3 原始工作观测 P95 从 4.117 降到 2.654 px，但 Jurka S10 五个双端窗口及 Inga S08 两个蓝带外沿窗口超限。统一缩至 23/64 后，三镜 R3 P95 略有回升，另有六镜其它材料回升。仅缩步的中间结果保留在 `bounded`。固定共同调整量重新求解这九镜。Okada S04 的首个提案触发三个颜色窗口，减半后通过。最终候选 `guarded` 采用 X +1.765 cm、Y +2.398 cm、表观高度 −1.923 mm，四半径固定。
- 七套 93 镜、59,727 次曝光和 59,634 个帧间间隔，18,671,498 个工作读点及 2,642,241 个档案读点，零留出。最终候选 51 个有 R3 工作观测的镜头，其原标签和修订标签 P95 均改善，合并分别为 3.457 和 3.446 px。原标签达到 8 px 的数量由 6,157 降至 3,599。逐镜工作包、档案包的冰面、围挡、广告与整体 P95 均无回升。29 个双端窗口、11 个整窗六读法窗口和原颜色窗口均未触发。59,501 个有光流支持的间隔，背景光流 P95 为 0.5080 → 0.5087 px。Chen Xi Jin S02、S17 的 3 个、4 个新增点 P95 分别增加 0.109、0.038 px，Nayeon Ko 合并原标签 P95 仍有 17.961 px。
- 用每次曝光有效外沿读法的中位数作比较，统计绝对横差中位数。Jurka 前段 32 次为 1.90 → 0.66 px，后段 14 次为 0.35 → 1.70 px，Okada 的 20 次为 7.96 → 6.10 px。这里直接使用各版连续相机。上节的局部相机重估试算采用不同口径。全体 73 次整窗无遮挡曝光为 2.16 → 1.81 px，33 次相对移动支持子集却为 2.32 → 2.93 px。

**另外的原片对照试验。** 该部分固定相机核查其它材料，没有写入上述联解。七套中有 39 镜含相关直接读点，重新读取 lane1 的 F 端横线和 F2 中外圈共 575,220 个工作观测，485,199 个位置有相应的原片信号。每个位置复用 `ptz_house_support.verify` 核对法向剖面。以现用相机和原站位的法向导数试算参数，使用 2 px 稳健尺度，原精度按镜内同种材料读点数的平方根折减。另试原精度和按镜均衡。固定最终候选相机，用实际三维路径、原生逐行投影和同分支最近站位重新验收。数据在 `guarded/native_paths.csv`、`native_models.csv`、`offsets.json`、`offset_replay.csv`。表观高度会吸收取边、机位和相对尺度偏差。

- lane1 横线有 40,551 个原片支持位置。只动平面线位，十个主机镜头各自要求负向，九个端机镜头和三个副机镜头各自要求正向。分组估计主机 −6.69 cm、端机 +9.59 cm、副机 +13.47 cm。增加表观高度自由度后，Jurka 后段 303 个位置的绝对误差中位数 4.38 → 1.83 px，副机 474 个位置却由 2.69 增至 5.91 px。先核对副机看到的横线实体、取边和同曝光相邻直线。
- F2 有 444,648 个原片支持位置。平面圆心、半径和表观高度一起试算，主机、副机、端机的合并 P95 均下降。Okada S05 的 246 个位置中位数 6.80 → 1.68 px，P95 为 13.29 → 4.97 px。但 38 镜中 11 镜 P95 回升，含 Inga S03 的 4.92 → 6.64 px。以三种镜头权重分别得到 −4.98、−5.39、−7.90 mm。用 R3 全步试验的 −5.35 mm 固定 F2 高度也能改善该段。后续优先检验同一曝光的 F2 与邻近直线是否共享投影偏差，保留这 11 镜回归检查。


### 2026-12-15　R3、F2、邻线与 lane1 机位反向偏差

**继续使用 `lane4_side_1118` 和七套现用相机。** 上一节的 `guarded` 仍为候选。本次不调整登记值或原观测权重。对照见[原片复核页](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/depth/index.html>)、[逐镜复投](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/depth/reprojection.csv>)和[复算说明](../../docs/PTZ_EXPERIMENT.md#同曝光冰面深度与机位交叉检验)。统一入口为 `ptz-experiment --stage house-depth --resume`。

检查七套 93 镜的 59,727 次曝光时钟。81 镜的 32,606 次曝光进入原片复测，3,626,493 个工作直接读点中 3,098,444 处有相应信号。独立横线扫描覆盖 950,452 个站位，保留遮挡、弱信号和路径冲突记录。固定现用相机，将 1,172,810 个中外圈及横线有效位置按原分支重新投影。未重做连续相机联解，帧间结果沿用前一轮。

**共同高度。** 在同一口径下保留圆心、半径或线位、倾斜自由度，两个靶圈合算为 −6.20 mm。加入同帧邻线后为 −0.28 mm。下表的独立增量相对各节目现用标线光学平面，P95 为绝对法向残差，单位 px。双圈值那一列也让每条线重新调了线位和倾斜。

| 材料 | 有效位置 | 各自高度增量 mm | 现用 P95 | 仅平面 | 用双圈高度 | 圈线合算 | 各自拟合 |
|---|---:|---:|---:|---:|---:|---:|---:|
| R3 | 549,129 | −7.25 | 3.95 | 3.71 | 2.99 | 3.65 | 3.00 |
| F2 | 444,648 | −5.38 | 6.05 | 4.60 | 4.52 | 4.52 | 4.34 |
| lane1 F 横线 | 40,173 | +7.40 | 5.19 | 5.15 | 7.47 | 5.23 | 4.46 |
| lane2 F 横线 | 113,304 | +5.10 | 3.74 | 3.74 | 6.59 | 3.85 | 2.87 |
| lane3 F 横线 | 25,556 | −3.39 | 2.74 | 2.51 | 2.43 | 2.48 | 2.39 |

- 使用双圈高度时，R3 按节目汇总时七套都改善，51 镜中仍有 11 镜退步。F2 有 13/38 镜退步，Inga 全片 4.45 → 5.28 px，S03 为 4.91 → 7.27 px。lane1 六套节目退步，lane2 七套都退步。只给 lane1 自己拟合高度，副机 P95 仍会从 4.95 升至 8.17 px。改用上一阶段候选相机、统一绝对光学平面、调整镜头权重、只靠围挡广告重估局部 PTZ，均保留双圈与前两条横线高度方向相反的结果。
- 两圈同帧有 322 次，均为端机，Jurka 190、Inga 131、Stefania 1。现用相机下传递画面上下位移的绝对差中位数 0.90 px，传递同一高度的双向平均绝对差中位数 3.64 px。前者在 258 次更小。Jurka S10 原片 02:45.580，PTS 2119424，实测 R3、F2 边缘均偏下。Inga S03 的 44 次中有 34 次更符合共同高度的相对比例，但连同圆心半径一起套用后仍在 01:00.040，PTS 768512 出现 F2 过冲。
- 七套节目均有靶圈和两条以上邻线同时可测的曝光，R3 共 5,380 次、F2 共 5,618 次。扣各自试算的平面项，R3 与 B2 同帧 4,239 次，表观高度差绝对中位数按主机、副机、端机分别为 2.37、10.18、6.37 mm。F2 与 lane2 横线同帧 5,853 次，依次为 9.39、11.69、8.20 mm。部分纵线的剩余高度曲率不到 1%，不能据其估计实际冰厚。

**lane1 的方向。** 复测带心相对投影，向下为正。主机 12 镜、939 次曝光，逐点中位数 −2.29 px。副机 6 镜、294 次，+2.48 px。端机 9 镜、1,493 次，−2.40 px。换算到场地 X，逐点中位数分别 −7.74、+16.80、+10.25 cm。主副机都有读数的 Okada Mei、Jin Shuxian、Chen Xi Jin、Nayeon Ko 四套全都反向。横线十个分段均复现，改宽窗口和双边中心均保持。Jin Shuxian S22 的异常负向读数在 31 次曝光中有 232/233 个位置更贴近 F1 外弧，均未达到每帧 5 个干净位置，保留为身份冲突。

- 近似关系为沿 X 的表观位移 = 线位变化 + 端点差 × (站位 − 0.5) + 高度响应比 × 表观高度变化。前述三机位按实测位置的响应比中位数为 −8.55、−20.95、+9.87。主、副机在横线同一侧，端机在另一侧。两两解线位、倾斜和高度，主机加端机要求 +9.90 mm，主机加副机 −15.88 mm，端机加副机 +0.07 mm。在主机加端机的方案下，副机预测 −20.46 cm，实测 +16.80 cm，像素偏差中位数 5.41 px。
- 按相邻曝光横向运动的正负方向分组，两组都复现反向。单独取消逐行读出、入瞳随焦距变化或 Brown 畸变，按围挡广告重新定向，主副机的方向仍相反。F2 与 lane1 同帧且法向接近竖直时，主机仅 178/759 次同向，端机 30/314 次，副机 55/59 次，其中副机 50 次来自 Okada S06。副机是局部一起偏下，主机与端机有更大的线间相对偏差。
- 高度与投影纵横比可以互相补偿。只按横线估计，主机降低约 2.16 cm、副机抬高 1.78 cm、端机降低 1.68 cm。每项重新用围挡及广告微调 PTZ。三种方案共同有支撑时，按曝光取上下偏差中位数，再取绝对值中位数。主机横线 587 次从 2.83 改善至 0.94 px，B1 的 190 次从 1.32 恶化至 4.61 px，F2 的 508 次从 0.65 恶化至 1.66 px。副机 B1 的 177 次中位数从 2.74 降到 0.85 px，P95 却从 5.57 升到 8.54 px。单改焦距纵横比时主机横线同样改善至 0.97 px，B1 恶化至 4.08 px。详见[同帧其它材料](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/depth/transfer.csv>)。

**副机交点补查。** 从同曝光原片直接点要求横线和两侧纵线均有支持，主机 345 次、端机 133 次，副机 0 次。另按独立横线的 294 次副机曝光投影两端。近侧纵线 edge2 交点有 192 次在画内，188 次离边界足够远，86 次有完整无遮挡的 36 px 半宽窗口。远近两端同时在画内 77 次，同时有完整无遮挡窗口 29 次。近侧纵线在交点两侧 7 m 内按同一窄带读法仅 1 次有 5 个一致位置。详见[原片交点覆盖](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/depth/junction.csv>)。

对这 86 次在距交点沿纵线不超过 6 m、离横线法向距离 25 至 175 px 的位置，沿纵线法向采 ±72 px 亮度。比较 18、29 px 背景窗，在交点两侧分开读。67 次两边都有足够剖面，无一次两边和整段读数的极差在 4 px 内。再遮掉其它已知冰线与靶圈投影，直线及曲线分别取 20、28 px 总宽。使用 12、18、24 px 三组肩距在 ±20 px 内找中心，要求各搜索位置至少 7 条剖面，三组中心极差 ≤ 3 px，中位中心绝对值 < 19 px，三组亮度下陷均 ≥ 2.5 且弱侧 ≥ 1.25。合并两侧时 11 次通过，均为 Okada Mei S06 的 01:44.040 至 01:44.240。分开读仅一侧通过，未产生可信双侧交点。见[宽剖面](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/depth/broad.csv>)与[竞争路径排除试验](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/depth/competing.csv>)。这三张表和原片页面属于本轮补充检查，未加入共同高度求解。

反向偏差定位在不同视角下近侧横线与其它材料的相对投影。现有数据尚不能唯一分离机位高度、投影纵横比和局部标线位置。下一步优先从更宽的副机画面补近侧交点，沿原片中连续可见的纵线追踪到交点两侧。用 B1、F2 和非冰面参照检验局部尺度，保留 Inga S03、S07 和副机 B1 高残差段作为退步检查。


## 2026-12-15　lane1 双端交点与副机局部投影

维持 `lane4_side_1118` 和七套节目现用相机。此次复测和联合试算均不写入正式参数。[原画与读数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/corners/result/index.html>) · [逐帧表](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/corners/result/frames.csv>) · [验证摘要](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/corners/result/verification/summary.json>) · [逐镜重投影](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/corners/result/verification/replay.csv>)。

**补充回放。** 女单短节目全场原片 `oxXu1avhrvs.mp4`，1920 × 1080，时基 1/15360。代理图按 5,120 PTS 扫描 58,680 个时点，检查围挡和广告组合，排除七套节目对应区段。人工复看构图、近栏、靶圈扁率和 B1 深度。用 [ptz_ice_corners.json](ptz_ice_corners.json) 所列三段副机、两段主机做原片复测。逐帧读取 311 帧，按广告轮廓重定向的支撑检查通过 261 帧，其中副机 197。两段主机都缺少可夹住横线的 B1 参照。原有七套重新解码横线有效的 2,726 次曝光。回放原始帧不折算为独立节目或按 50 Hz 去重。

- 原有副机 294 次仍无完整双端。新增副机的近侧交点有 20 帧可由两侧纵线和横线推算，其中 4 帧两端和 B1 均通过，全部来自同一段。原片 PTS 为 19457792、19462656、19463680、19463936。后三帧也有 F2，对应整场 00:21:07.100、00:21:07.167、00:21:07.183。近侧横扫可避开横线和 F1 在斜法向剖面中的亮度峰。交点的横向坐标对斜率很敏感，只把直接测得的色带用于量化。
- 以 F1 或 F2 的上下外沿和 B1 的局部分段为参照，分别在横线两半所在的像素列内插，再沿图像 y 内插。横线本身不参与估计。七套节目有 13 镜 336 次曝光、394 个可检验半段。三段新副机有 97 个原帧、123 个半段，其中 97 个半段同时具备 F1、F2。下面逐半段统计，正号表示原画带心在投影下方。剩余量来自同帧差分，工作版保留原偏差。

| 来源 | 半段 | 原始有符号中位数 px | 剩余有符号中位数 px | 绝对偏差 P95 前 → 后 px |
|---|---:|---:|---:|---:|
| 七套主机 | 173 | −1.03 | −0.87 | 2.74 → 1.34 |
| 七套副机 | 68 | +2.22 | −0.22 | 2.81 → 1.23 |
| 七套端机 | 153 | −0.87 | −0.64 | 2.45 → 1.32 |
| 新增副机 | 123 | +2.34 | −0.18 | 3.71 → 1.57 |

新副机绝对偏差中位数 2.34 → 0.33 px。只看同时有两圈的 97 个半段也有 2.20 → 0.32 px。以 Okada Mei S06 为参考机位，用 Jin Shuxian S06、Chen Xi Jin S14 的登记物理参数分别重新对广告定向，前者 108 个共同通过的半段原始偏差中位数 +2.37 → +0.41 px，后者 106 个 +2.33 → +0.47 px。差分后分别 −0.17 → −0.15、−0.21 → −0.08 px。Nayeon Ko S04 有 50 个分段通过广告定位，未通过同帧内插。见[物理机位敏感性](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/corners/result/verification/rigs.csv>)。副机原先的正偏大部分随局部参照共同变化，单独移动横线会重复补偿。换机位同时影响若干参数，尚未唯一定位到某个物理量。

**场地与连续 PTZ 试算。** 93 镜，原有法方程计数 22,122,679，横线 53,181 行，零留出。检查 59,727 次曝光和 59,634 个中点的投影变化。局部 16 镜等权差分解为 X +1.12 cm、两端差 −1.65 cm、表观高度 +2.24 mm。联解约 +1.22 cm、+3.00 cm、+6.27 mm。加入差分前表观高度为 +6.27 mm，旧观测在联解中的影响明显更大。以下为先按镜求 P95 再跨镜取中位数。

| 机位 | 镜头 | 工作版 px | 固定场地只调 PTZ px | 指定局部解并调 PTZ px | 联解 px |
|---|---:|---:|---:|---:|---:|
| 主机 | 12 | 4.34 | 4.34 | 3.98 | 3.19 |
| 副机 | 6 | 3.19 | 3.00 | 3.49 | 5.03 |
| 端机 | 9 | 3.71 | 3.72 | 2.72 | 2.94 |

副机 6 镜相对固定场地对照全部退步。三段新副机局部剩余绝对偏差中位数在联解一阶预测下依次为 0.31 → 1.17、0.62 → 1.17、0.40 → 1.39 px。Inga S03、S07 的 F2 重投影 P95 从工作版 4.91、6.62 变为 4.90、6.60 px。Jin Shuxian S06 的 B1 为 8.05 → 8.38 px。连续 PTZ 未发布，帧间检查中最大的单点位移 6.68 px 出现在 Nayeon Ko S04 的固定场地对照和联解两者中。

**B1 复核。** [高偏差旧点](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/corners/result/verification/conflicts.csv>)同时保留原行号、投影、读点、围挡命中和最近其它冰线。Jin Shuxian S22 的 48 个超过 20 px 的点中，16 个落在围挡面，28 个在其它冰线 3 px 内，合计 44 个。Nayeon Ko S08 同类 27 个全部在其它线 3 px 内。两镜分别回看 02:34.160、02:27.720，前者最差点落进广告区域，后者最差点距 lane4:edge0 仅 0.38 px。保留全部旧点及失败标志。

Chen Xi Jin S14 的 83 个超过 10 px 的点均无上述冲突。原片 02:34.640 至 02:34.740 六个连续曝光和 02:35.160 另行复核。图像每 32 px 一列，取横向 19 px 亮度中位数，沿 y 在投影 ±45 px 内独立搜索。以 12、16、19 px 三种肩距检验带心，遮挡和弱对比位置不用。233 个有效列，前六帧纵向中位偏差 −12.54、−10.10、−10.33、−9.13、−8.41、−7.48 px，最后一帧 −4.01 px。只看能重新用非冰面定位的前五帧，将逐行读出试设为 15 ms 仍剩约 −12.50 至 −9.09 px。取消入瞳变化几乎没有改善。畸变关停试验多数时点缺少有效重定向结果。见[补充逐列检查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/corners/result/bottom.csv>)与[相机敏感性试验](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/corners/result/bottom_optics.csv>)。这两张补充表及原画页单独生成，不参与联合试算。下一步针对变焦时 B1 的画面边缘偏差做多景深同步测量，在物理相机约束下区分焦距变化、行时刻和倾斜。


## 2026-12-15　旧直线观测归属与变焦时的近远投影

[原画与逐镜复核页](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/zoom/index.html>)　[逐行决定](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/zoom/decisions.csv>)　[固定验收集](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/zoom/replay.csv>)　[同曝光近远材料](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/zoom/depths.csv>)

**结论。** 继续使用当前工作场地和七套节目原控制点。新增观测改绑与停用仅用于复算。共同场地、相机参数和既有原片数据均未改写。复算命令见 [PTZ_EXPERIMENT](../../docs/PTZ_EXPERIMENT.md) 末节，顺序为 `house-identity`、`house-zoom`。最终清单以 `opening_joint/separation/zoom` 为准。

**观测与解算。** 93 镜、59,727 次曝光、59,634 个帧间中点，原始求解输入 21,313,739 行。复审 147,981 个冰面疑点，对其中 59,721 个做局部轨迹及相邻帧检查，再反投影检查旧直线落在色带内的情况。9,731 点有相邻原画成对边界证据，146 点已在第一轮判为混读。Nayeon S04 的原画 01:08.400（PTS 875520）有 20 个 lane3 点沿 R3 同一段深色环带内部走。分辨内外两条边后，保留原点并停止用于直线求解。

| 节目 | 改绑 | 混读停用 | 非冰面停用 | 快速变焦曝光 | 同帧冰面、围挡、广告 | 其中可比近远冰面 |
|---|---:|---:|---:|---:|---:|---:|
| Stefania | 0 | 0 | 0 | 415 | 236 | 180 |
| Inga | 49 | 1,042 | 12 | 117 | 40 | 2 |
| Jurka | 0 | 0 | 0 | 84 | 57 | 57 |
| Okada Mei | 1 | 0 | 0 | 192 | 134 | 69 |
| Jin Shuxian | 26 | 233 | 156 | 218 | 132 | 87 |
| Chen Xi Jin | 123 | 571 | 1 | 344 | 200 | 134 |
| Nayeon Ko | 1,854 | 8,995 | 254 | 85 | 74 | 46 |
| 合计 | 2,053 | 10,841 | 423 | 1,455 | 873 | 575 |

旧 B1 的 391 个原验收大偏差中，36 点改绑、85 点混读停用、53 点落入围挡停用。217 点保持原绑定，其中 72 点仍有竞争路径。Chen Xi Jin S14 的 83 点全部保留。另有 22,626 条全材料竞争路径记录，数量包含上述 72 条。保留旧准入，变焦局部读数避开这些行。当前版自动生成且来源仅标记为 `native` 的观测不参与自动改绑。

同一原片验收集比较固定场地的旧输入和修正输入，保留验收集中的已停用行。R3、F2、B1 和 lane1 横线 P95 分别为 3.8871 → 3.8867、6.0222 → 6.0228、4.0918 → 4.0914 和 5.1854 → 5.1853 px。R3 最大残差 49.88 → 50.05 px。连续 PTZ 复算前后，检查点在曝光和中点的位移最大为 0.287 和 0.287 px，均位于 Nayeon S05。故保留材料证据用于下一次求解，暂不换版。

**变焦与景深。** 在 7,802 次原片曝光里进行局部重读。575 次快速变焦曝光有相距至少 6 m 的两种冰面材料及围挡、广告支持。按围挡和广告重定位，近远纵向残差之差的绝对值中位数 2.13 px，P95 为 9.33 px。焦距近稳的 1,018 次曝光为 2.34 和 8.65 px。按镜头内相同材料组合扣除常量后，856 组观测的焦距、角运动、读出、入瞳联合灵敏度拟合将中位数从 0.777 降至 0.766 px，P95 从 3.409 降至 3.295 px，23 镜中 12 镜改善。主机分开试算时中位数 0.724 → 0.784 px，副机 0.680 → 0.715 px。统一时移、逐行读出或入瞳调整都未获得稳定的跨镜支持。

Chen Xi Jin S14 的 02:34.680（PTS 1979904）同帧内，B1 和 F1 中圈距镜头约 24.9 和 36.8 m。原工作版纵向偏差为 −10.33、+3.45 px，非冰面重定位后为 −14.85、+0.74 px。相隔 40 ms 再测，B1 和 F1 外圈仍为 −12.36、−0.21 px。B1 能以相同画面列复测的五组反向变焦配对均来自该镜，至少一侧广告支持偏弱。用 `ptz_rail_profiles.scan` 和 `detect_rows` 单独复读 1,455 次快变焦曝光和 54 次慢速配对曝光。每条边至少 4 个站位、跨度 ≥ 384 px、偏差绝对中位差 < 3 px，1,114 次快变焦曝光上下沿均通过。五组反向变焦在扣除上沿或下沿差异后，B1 的差值中位数仍为 −8.57 或 −11.84 px。横摇和所见的物理站位同时改变，不能据此指定统一镜头延迟。[围挡复读](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/zoom/rail_check.csv>)、[配对](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/zoom/rail_pairs.csv>)、原画裁切和复核页是单独生成的复核材料。

下一步先分离同一实体在画面边缘、不同物理站位及横摇速度下的偏差。优先补齐 Inga 双景深同帧读数，并用其它镜头和回放独立核对反向变焦。


## 2026-12-15　同一实体在不同画面位置和变焦速度下的复核

继续使用 `lane4_side_1118` 和七套节目原工作控制点。没有改写共同参数或节目输入。新增 [固定场地位置复核](../../docs/PTZ_EXPERIMENT.md) 已接入 `ptz-experiment --stage house-edge-motion`。本次使用 `ptz_experiment.json`、`ptz_house_print.json` 和原实验目录 `events/ankara_2026/qa/house_print_1214`，加 `--resume --workers 4 --max-new-npz-gib 0.12`。本阶段 [摘要与校验清单](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/edge_motion/summary.json>) 以外的两张复核图是从原画生成的说明材料。早期试选、失败记录和作废的试算汇总收在 `exploration`。

### 一致的偏差出现在 B1 和 F1 之间

[三个镜头原始亮度与投影对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/edge_motion/b1_f1.png>) · [各直线和靶圈的配对明细](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/edge_motion/bands_arcs.csv>) · [曝光内近远材料同列检查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/edge_motion/columns.csv>)

取原画 y 减投影 y，向下为正。下列结果固定用 B1 带心的偏差减 F1 外沿偏差。负号表示与 F1 相比，B1 的投影在原画中相对偏下。端机与副机所见的近远次序相反。

- 先按每帧最远和最近的材料比较，覆盖所有变焦速度。通过围挡、广告和同列条件的 B1 与 F1 有 157 次曝光，来自 5 个节目 7 镜，全部为负。进一步取全部可配对分支，每帧可能有两侧弧。有纵向参考的 184 次曝光、216 组都为负。保留部分重合列和失败记录。
- 对每条外沿和相应的环带内侧边缘，分别排除距其他预测路径 < 6 px 的列。主要竞争对象包括 A4、F1–R1 连接线和同环另一条边。两边都干净且至少 4 列、跨度 ≥ 96 px、每列景深差 ≥ 6 m 的只剩 **46 次曝光，5 镜，全部同向**。其中副机 31 次、端机 15 次。B1 减外沿中位数 −7.37 px，减同环另一条边 −6.67 px，逐列取环带两边均值后 −6.98 px。B1 自身偏差中位数 −4.15 px，F1 外沿 +3.29 px。两处都要核对。按同样条件比较 B1 与 F2，共 100 次曝光，按曝光合并分支后中位数 +1.49 px，仅 29 次为负。
- 46 次里 Jin Shuxian S06 占 27 次，Inga S03 占 14 次，Okada Mei S06 占 3 次，Chen Xi Jin S14 和 Nayeon Ko S03 各 1 次。主机、Jurka、Stefania 没有满足这组严格条件的样本。仅 3 次快速变焦，均来自 Inga。6 次近稳曝光的偏差中位数仍为 −8.32 px。局部读边半窗和竞争线筛选都可能影响入选范围。
- 例帧为 Chen Xi Jin S14 的 02:35.060（PTS 1984768）−8.40 px，Jin Shuxian S06 的 00:51.040（PTS 653312）−7.87 px，Inga S03 的 01:03.000（PTS 806400）−5.88 px。节目原生时基均为 1/12800。

### 变焦与边缘效应

[原配对的实体覆盖](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/edge_motion/recheck.csv>) · [新配对](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/edge_motion/matches.csv>) · [亮度剖面](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/edge_motion/profiles.csv>) · [动态模型对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/edge_motion/models.csv>) · [跨节目检验](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/edge_motion/programmes.csv>)

Chen Xi Jin S14 原来的 5 组反向变焦同列配对都没有足够的共同实体范围，最大重叠跨度约 58 px。例帧 PTS 1979392 和 1997312 的 B1 路径参数分别覆盖 0.919–0.980、0.757–0.888。原来的 −9.37 px 不能归给变焦。第一帧 23 个通过复查的 B1 列，原估计与高斯亮度剖面的偏差中位数为 −13.08 和 −13.12 px。该镜另有 3 组快速拉远与焦距近稳的同段 B1，扣除围挡和广告参考后分别相差 −2.77、−3.31 和 −3.29 px。

[快速拉远和近稳的候选原图](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/edge_motion/same_columns.png>) 中，02:34.680 的同列 B1 减 F1 候选偏差为 −12.73 px，02:34.820 为 −8.69 px。两帧分别只有 1 和 0 列通过环带两侧的竞争路径检查，因此不计入上述 46 次严格验收。图中点只表示候选原画边缘。最初快速段 5 次同列候选差为 −10.53 至 −12.73 px，仍须补测足够干净的 F1。

同一镜头内限制焦距比 ≤ 1.05 并控制运动后，21 镜 190 组边缘与中部的纵向差绝对值中位数 0.59 px，P95 为 2.13 px。19 镜 117 组横摇对照为 0.46、1.58 px。12 组反向变焦同镜配对全来自 Stefania S08，均不满足位置接近的要求。跨镜头反向变焦且位置接近的 10 组来自 4 个镜头组合，中位数 1.05 px，P95 为 2.48 px。

从全场回放排除七套节目及已有回放窗口，另取 5 个片段共 159 次原生曝光，118 次通过遮挡外印刷定位。R2 同一段外弧在 PTS 138299648 和 224437760（1/15360）反向变焦下差 +1.65 px，画面横向移动约 958 px，横摇方向相反。回放的 42 次快速变焦中有 18 次具备可插值实体位置，未获得新的同曝光双景深对照。回放动态系数移用检查只覆盖主机 2 镜 20 次曝光。

七套节目共检查 93 镜的速度，在 44 镜的 7,802 次原片曝光重读，包含全部 1,455 次快速变焦。下表的完整双景深沿用上阶段非冰面重定位结果。新增列仅为额外得到纵向参考和同帧双景深的曝光。最后两列是固定站位动态偏差的 P95，移用列用其余节目的诊断系数计算。实际节目拟合继续采用全部有效观测。

| 节目 | 快速变焦 | 完整双景深 | 新增纵向 | 去重合计 | 原 P95 px | 移用 P95 px |
|---|---:|---:|---:|---:|---:|---:|
| Chen Xi Jin | 344 | 134 | 19 | 153 | 2.100 | 1.885 |
| Inga | 117 | 2 | 10 | 12 | 2.559 | 2.603 |
| Jurka | 84 | 57 | 0 | 57 | 1.345 | 1.423 |
| Jin Shuxian | 218 | 87 | 36 | 123 | 2.446 | 2.582 |
| Nayeon Ko | 85 | 46 | 6 | 52 | 1.537 | 1.462 |
| Okada Mei | 192 | 69 | 33 | 102 | 1.795 | 2.103 |
| Stefania | 415 | 180 | 47 | 227 | 1.809 | 2.006 |
| 合计 | 1,455 | 575 | 151 | 726 | | |

Inga S03 新增 5 帧 F1 和 B1，S05 新增 5 帧 R1 和 R3。S03 曾有一批偏差约 +40 px 的 B2 候选，PTS 806400 的 10 列中有 8 列在 10 px 内靠近中线 C，全批未用于实体配对。不同材料、不同曝光的失败原因保留在原始数据里。

联合检验径向畸变及随焦距变化、横摇与俯仰时移、焦距时移、逐行读出和焦距随行位置变化。33 镜、3,378 次曝光、2,512 个镜内实体站位共 76,664 条动态偏差。扣除各站位固定偏差后，绝对中位数 0.475 → 0.471 px，P95 为 1.998 → 2.000 px，20 镜中位数改善。移用到独立回放的 P95 从 2.241 增至 2.284 px。七套节目中 5 套的移用 P95 变差。保留现有相机时序和镜头参数。

下一步先用 F1 两侧弧和 B1、F2 的同曝光观测拆分 F1 印刷位置、B1 带心与副机投影尺度。优先补主机和快速拉远的干净读数，并对 F1 靠近 A4 的区段做多条色带联合读边。


## F1 双弧、B1 带心与副机投影尺度

**决定继续用 `lane4_side_1118` 和七套节目的现有工作相机。** 缩圈改善主机和端机的上下弧，也使副机近弧和两套节目的整体贴边变差。共同半径、B1 线位、机位和镜头参数均保留。试算使用 [同列双弧流程](../../docs/PTZ_EXPERIMENT.md) 的 `house-arc-scale` 阶段，`--spec`、`--house-fit`、`--out` 和 `--resume` 沿用上节。

[摘要与校验清单](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/arc_scale/summary.json>) · [逐曝光读数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/arc_scale/exposures.csv>) · [同列比较](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/arc_scale/columns.csv>) · [连续 PTZ 核查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/arc_scale/clock.csv>) · [完整回投](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/arc_scale/exact.csv>) · [原画双弧](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/arc_scale/arc_profiles.png>) · [同列原画](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/arc_scale/stripe_and_arcs.png>)

### 哪些偏差能分开

原画向下为正。93 镜中 28 镜有 F1 候选，共 3,610 次曝光。17 镜 1,055 次曝光取到同列上下弧，754 次另有稳定的墙面 PTZ 约束。256 次也能配到 F2 两弧，364 次配到 B1，三者同帧 63 次。主机、副机、端机的三者同帧各有 4、40、19 次，各来自两镜。快速拉远新增覆盖 75 次双弧，其中主机 54 次，主机 42 次能在至少 4 列避开 A4 的影响。

| 机位 | 双弧曝光 | F1 中点偏差 | 下弧减上弧 | B1 减 F1 中点，同帧 | 加严到同列 | 同列曝光 |
|---|---:|---:|---:|---:|---:|---:|
| 主机 | 442 | +0.06 | −4.84 | +1.71 | +0.93 | 22 |
| 副机 | 444 | +3.48 | −0.40 | −4.00 | −3.77 | 253 |
| 端机 | 169 | −0.47 | −4.47 | +0.89 | +1.79 | 3 |

表内为各曝光有符号偏差的中位数，单位 px。副机三者同帧时 F1 相对 F2 中点 +0.27 px，B1 相对 F2 −2.60 px。两个靶圈更接近，单独移动 F1 会影响两圈相对关系。三种材料落在不同列，副机 F1、F2 的横坐标中位数约 312、1784 px。以 F2 弧间距的全部比例误差估计同一纵向尺度，扣除后 F1 外沿间距仍在主机、副机、端机分别剩 −1.00、+3.44、−4.51 px。各机位需要的修正方向不一致。

- [B1 与交叉线复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/arc_scale/support.csv>)。宽搜索与高斯带心的差值绝对中位数 0.06 px，P95 为 0.42 px。按同一批通过的列关闭交叉项，F1 中点变化 P95 为 0.09 px。还有 906 次曝光至少 4 列两段弧均未激活 A4 交叉项，主机间距偏差 −5.34 px，副机中点偏差 +3.56 px。两种算法共用原片，仍可能共同受冰层散射、模糊或选列影响。
- 副机同列的 B1 和 F1 光轴距离相差约 13 m。Chen Xi Jin S14 共 40 次，B1 减 F1 中位数 −7.99 px，Jin Shuxian S06 共 65 次，−7.23 px。这两个镜头的相对纵向尺度分别为 −3.51% 和 −3.28%。用同列比值预测第一圈的弧间距，逐曝光绝对误差 P95 分别从 1.87 降至 1.22 px、1.76 降至 0.98 px。Jin Shuxian S15 从 2.16 升至 2.75 px，Okada Mei S06 从 0.57 升至 0.89 px。该局部比例不适合直接写成副机常量。
- Chen Xi Jin S14，时基 1/12800。PTS 1979392、1979904 的上弧支持不足。1979904 为 02:34.680。紧接的 1980160、1980416、1980672 三次快速拉远曝光，B1 减 F1 为 −12.27、−11.70、−10.86 px，只满足同帧。另在该镜索引 1396–1410 和 1468 做了 [4 px 加密取样](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/arc_scale/dense_columns/frames.csv>)。从左到右保留相隔至少 16 px 的有效列，仍要求至少 4 列且跨度 ≥64 px。加密也未补齐前两帧。1981952 常规 4 列为 −8.78 px，加密后远离交叉线的 5 列为 −8.69 px。1997312 常规 8 列为 −8.70 px，加密后 9 列为 −8.27 px。加密复核单存，未重复进入统计或求解。

### 半径与连续 PTZ 对照

[墙面约束下的参数试算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/arc_scale/trials.csv>) 以 48,727 个直接读数比较多种解释。单改 B1 位置与倾斜使其 P95 从 5.12 升至 5.32 px。允许机位高度、纵横比、入瞳和变焦高度同时变化，B1 增至 6.54 px。再放开两圈位置、半径和横线，总 P95 从 5.70 降到 4.76 px，B1 仍升至 5.98 px。

[仅用弧间距试算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/arc_scale/chords.csv>) 得到 F1 外沿、中间边界半径增量 −4.06、−5.94 cm。独立按主机求为 −7.14、−8.04 cm，副机 −1.55、−1.97 cm，端机 −2.98、−5.28 cm。取共同增量重新投影。两组连续 PTZ 对照均从 21,313,739 行原观测的法方程恢复上阶段材料处理，另加入 195,185 个原画读数，沿用所有有效观测。复查 59,727 次曝光及 59,634 个镜内中点，两组投影探针最大差分别为 1.25 和 1.27 px。10,388 个双弧列中有 31 个在至少一个模型下失去交点，另记失败。下表对各组共有的 41,428 个边缘读数计算绝对 P95。间距按同列、同边界计算。两列误差单位均为 px。

| 节目 | 双弧曝光 | 三者同帧 | 贴边 P95，原半径 → 缩圈 | 弧间距 P95，原半径 → 缩圈 |
|---|---:|---:|---:|---:|
| Stefania | 92 | 3 | 4.93 → 3.59 | 9.20 → 6.20 |
| Inga | 197 | 1 | 5.64 → 3.56 | 8.60 → 5.00 |
| Jurka | 67 | 9 | 5.42 → 3.97 | 9.47 → 5.34 |
| Okada Mei | 99 | 28 | 4.35 → 4.48 | 3.66 → 3.22 |
| Jin Shuxian | 299 | 0 | 6.22 → 5.83 | 7.89 → 4.77 |
| Chen Xi Jin | 217 | 12 | 5.66 → 5.29 | 7.81 → 4.09 |
| Nayeon Ko | 84 | 10 | 5.25 → 5.78 | 6.62 → 4.98 |
| 合计 | 1,055 | 63 | 5.72 → 5.24 | 8.17 → 4.77 |

按机位看，主机贴边 P95 为 5.81 → 3.88，端机 5.48 → 4.20，副机 5.68 → 5.88。副机近弧 5.11 → 6.29，远弧 6.09 → 5.18。快速拉远合计 4.58 → 3.60。[新旧读数法向残差](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/arc_scale/normals.csv>) 中新增 F2 为 4.52 → 4.51，新增 B1 为 4.37 → 4.37。另在 6 段全场回放中复用 280 次印刷定位曝光，72 次得到双弧，1 次三者同帧。固定回放相机，贴边 P95 为 6.79 → 5.99，弧间距 6.01 → 3.47。Stefania 工作标线深度为 20 mm，其余六套和回放参考机位为 0 mm。试算时混用过两种平面，已按绑定逐一重算和回投校验，作废结果收在 `exploration`。

[旧侧点剖面](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/arc_scale/sides.csv>) · [端部原画](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/arc_scale/arc_sides.png>) · [通过局部梯度检查的样例](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/arc_scale/arc_local_edges.png>)。264 个旧侧点中 66 个受遮挡或遮挡信息不足，162 个未通过局部阶跃检查，36 个有相应方向的亮度边缘。后者有 25 个来自 Nayeon Ko S06。原画 PTS 1535232、1469184 的部分点在暗带内部纹理上，Okada Mei S06 的 PTS 1328896 则可见选手腿部遮挡。暂不据旧点决定水平半径。图中黄、青分别为原工作半径和缩圈试算，固定原相机，红叉为历史取点。

**下一步** 在副机重复经过相同实体位置的镜头中匹配焦距和画面列，比较 F1、F2、B1 相对投影与广告、围挡间距。优先用 Chen Xi Jin S14、Jin Shuxian S06/S15 和 Okada Mei S06 交叉检查。靶圈侧点需同时看见上下两弧的收口和正确的内外亮暗序列，再决定是否用于印刷半径。


## 副机同位置复测、跨景深试算与 F1 水平收口

**维持 `lane4_side_1118` 及现有七套节目相机。** 试验只写入 [convergence](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/convergence>)，共同参数及节目绑定均未改。副机的 B1 与 F1 同列间距确有偏差。F1、F2 分处画面两侧时还叠加了横向倾斜。直接按围挡倾斜修正冰面、只调机位高度、共同缩圈都会使其他材料退化。

### 原画配对

[冰线和双弧](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/convergence/matches.png>) · [同一曝光的另一只靶圈](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/convergence/opposite.png>) · [逐对列位置和结果](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/convergence/matches.csv>) · [没有覆盖的组合](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/convergence/support.csv>)。每个局部左侧为原片亮度增强，右侧为同一区域的工作投影黄线与直接观测青十字。上下分裁的 F1 与 B1 保留原横坐标。图上标注的是未经本轮 PTZ 试算的读数。像素残差为观测减投影，向下为正。

- 副机有 253 次曝光可在同一列读出第一圈四个弧点与 B1 带心。配对先限制焦距比不超过 1.05、画面列差 ≤128 px、中点纵坐标差 ≤108 px，五个冰面落点各自相距 ≤10 cm，每对曝光至少匹配两列。镜头组合内部不重复使用同一曝光。严格条件下节目之间有 24 对曝光，全场回放另有 1 对。
- Chen Xi Jin S14 与 Jin Shuxian S06 有 14 对、58 列。工作相机的 B1 减 F1 间距残差只差 −0.69 px。另在相同广告安装位置得到 12 对高度差，连续 PTZ 对照下两段的广告高度残差相差 +1.90 px。可对上的围挡位置有 6 对曝光，高度残差差 +3.95 px。首组原片 PTS 分别为 1984000、658944，间距误差为 −8.20、−7.21 px。
- Chen Xi Jin S14 与 Okada Mei S06 有 8 对、41 列，工作相机的间距残差相差 −4.72 px。第一对 PTS 为 1995008、1328640。锁定这些曝光，在另一侧独立匹配 F2 的四个弧点，5 对、48 列通过。连续 PTZ 对照下，Chen 相对 Okada 的 F1、F2、B1 残差差中位数依次为 +1.24、−0.51、−3.83 px。逐对算 F1 与 F2 的相对差再取中位数为 +1.81 px。放宽到 10%、256 px、18 cm 时有 8 对，结果 +1.88 px。
- [围挡斜率](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/convergence/inclination.csv>) 对上述 5 对曝光给出的相对差预测，上沿 +2.52、下沿 +2.51 px。逐对扣除两者均值后中位数为 −0.91 px。检查每段自身的双圈曝光，Chen 的 12 次曝光中 F1 与 F2 相对残差绝对值中位数从 1.57 增到 4.97 px，Okada 的 28 次从 0.32 增到 3.14 px。墙面斜率无法直接用于整张冰面。横向倾斜也解释不了同列的 B1 和 F1 间距。
- Jin Shuxian S15 的 53 次同列曝光焦距约 12,760 至 14,339 px，与上述三段没有严格匹配。放宽后与 Nayeon Ko S04 有 4 对，间距残差相差 +0.12 px。该段自身广告高度残差 +1.14 px，围挡高度残差 −2.32 px，方向相反。该段没有能同时配到的 F2。

### 试算与退化

还原 93 个镜头、21,313,739 行原始及历史观测，另纳入 195,185 行准入冰面读数，按原有标线深度逐一检查 59,727 次曝光和 59,634 个镜内中点。原画双边复读涉及 1,259 次曝光。副机 27 个镜头都测试同一组安装增量。逐镜头试算只改动有至少 8 次同列曝光的 5 个镜头。连续 PTZ 按一次线性化响应调整，完整相机模型回投。14 行在部分试算中失去交点或同列配对，保留记录后以共同可见读数对比。

[副机各组绝对 P95](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/convergence/metrics.csv>)，单位 px。高度试算仅对准同列间距。共同、分镜和受约束三组均联合考虑高度、入瞳、纵横比与横向位置。最后一组另限制各镜头的复读材料和墙面点中最差 5% 的平均误差。

| 读数 | 数量 | 对照 | 仅高度 | 共同增量 | 分镜联合 | 加全镜约束 |
|---|---:|---:|---:|---:|---:|---:|
| B1 减 F1 同列间距 | 253 | 8.37 | 1.34 | 6.26 | 4.06 | 8.06 |
| F1 弧中点 | 444 | 4.72 | 6.96 | 4.71 | 5.33 | 4.72 |
| F1 与 F2 同帧相对高度 | 40 | 2.01 | 2.49 | 2.18 | 2.32 | 2.03 |
| 广告高度 | 287 | 4.86 | 2.46 | 3.48 | 2.81 | 4.75 |
| 围挡高度 | 407 | 5.13 | 4.69 | 4.98 | 3.40 | 4.94 |
| 全镜头复读 B1 | 37,278 | 5.02 | 5.93 | 4.87 | 4.19 | 5.01 |
| 全镜头复读 F2 | 29,442 | 7.03 | 9.24 | 6.89 | 7.62 | 6.92 |
| 全镜头原始围挡点 | 1,109,996 | 4.53 | 6.37 | 5.38 | 5.71 | 4.57 |
| 全镜头原始印刷点 | 1,228,949 | 5.31 | 6.03 | 5.46 | 5.42 | 5.31 |

[逐曝光](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/convergence/exposures.csv>) · [相机参数与时钟检查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/convergence/clock.csv>)。受约束组相对对照的投影探针最大位移为曝光 7.46 px、中点 7.53 px。Jin Shuxian S06 的原印刷点 P95 仍从 11.11 增到 11.45 px。下表汇总全机位同列间距的绝对 P95，Stefania、Inga 和 Jurka 的同列支持均来自其他机位。

| 节目 | 同列曝光 | 对照 | 分镜联合 | 加全镜约束 |
|---|---:|---:|---:|---:|
| Stefania | 13 | 1.69 | 1.69 | 1.69 |
| Inga | 8 | 1.79 | 1.79 | 1.79 |
| Jurka | 2 | 1.85 | 1.85 | 1.85 |
| Okada Mei | 76 | 3.66 | 2.60 | 3.84 |
| Jin Shuxian | 119 | 8.36 | 4.19 | 7.78 |
| Chen Xi Jin | 40 | 8.80 | 4.10 | 8.82 |
| Nayeon Ko | 20 | 3.83 | 2.77 | 3.80 |

### F1 侧点

[两端原画与横向半高位置](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/convergence/flanks.png>) · [二维拟合与失败样例](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/convergence/closing.png>) · [逐点资格](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/convergence/tips.csv>) · [同帧两端](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/convergence/diameters.csv>)。黄色为工作模型，青色为纵向梯度，红色分别为半高位置和二维拟合候选。图中有未通过项。3,610 次候选曝光中 3,553 次得到可检查的椭圆，14,108 个单端中 7,815 个出画或越界，2,835 个遮挡或无可靠掩码，3,458 个可实测。

1,216 个端点可读出上下弧合拢和正确方向的横向半高过渡，同曝光两端共 82 对，其中外圈 7 对、中间亮区 75 对。中间亮区表观半径较投影小约 7.61 cm，54 对来自 Inga S09。原片 PTS 2460160 可见两端内收。进一步要求二维模糊积分拟合在三种窗口或光度模型下稳定，并与横切相符，得到外圈 533 个、中间边界 56 个单端，尚无同一曝光两端均通过的直径。

固定对照相机，只改变上一轮试算的两条半径。外圈缩小 4.06 cm，主机 361 个侧点 P95 从 18.71 降至 4.97 px，副机 99 个从 10.78 增到 20.07 px，端机 73 个从 10.23 增到 20.33 px。中间半径缩小 5.94 cm，56 个单端 P95 从 39.74 降到 14.32 px，其中 48 个来自 Inga S09，端机无有效读数。保留中间亮区偏小的证据，暂不据此修改实体半径。

**下一步** 固定两圈半径，优先利用同一镜头中 B1 沿横向连续通过的不同位置，以原片多列色带轮廓和同帧围挡、广告竖边独立检验画面横向倾斜和随景深变化的垂直误差。先检查 Chen Xi Jin S14 与 Okada Mei S06 的五组双圈匹配能否在不牺牲同列间距的条件下同时解释，再查 Jin Shuxian S15 广告与压条反向的问题。


## B1 横向复读、固定双圈与同位置广告复核

**保留 `lane4_side_1118` 与七套节目现有相机。** 这次改进了原画复核。横滚无法同时解释冰线和围挡的倾斜，逐镜头调整相机可减轻跨景深的相对误差，但双圈和围挡的绝对位置变差。Jin Shuxian S15 上次的大部分反向报警来自比较位置不同。另发现 Ad14 右边缘在主机、副机上都有持续的斜率偏差。

[复现方法](../../docs/PTZ_EXPERIMENT.md#同位置的冰线斜率广告与围挡高度--house-transverse) · [本轮试验](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse>) · [完整统计](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse/metrics.csv>) · [相机增量与验收](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse/clock.csv>) · [摘要及校验值](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse/summary.json>)。沿用上一轮 `ptz-experiment` 输入与 `qa/house_print_1214` 输出，指定 `--stage house-transverse --resume`。数据盘新增约 14.7 MiB，包含首轮结果、压缩剖面和复核小图。

### 冰线与双圈

[Chen Xi Jin S14 与 Okada Mei S06 原画](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse/raw0.jpg>) · [第二组原画](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse/raw1.jpg>) · [逐列汇总](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse/exposures.csv>) · [同一段冰线反复入画](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse/revisits.csv>) · [固定跨镜头配对](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse/pairs.csv>)。

- 从 2,826 次曝光重取剖面，74,059 个 B1 位置中 61,346 个可独立读出两侧半高，带心与原读数之差的绝对值 P95 为 0.283 px。同一镜头中匹配了 216 对不复用曝光，画面横移绝对中位数 269 px。第二次在相邻列之间插值。带心残差变化绝对中位数 0.47 px，P95 为 1.45 px。斜率变化绝对中位数 0.56，P95 为 2.38 px/1000 px。
- 五组严格匹配的 27 对 B1 列都通过半高复核。按 Chen 减 Okada 计算，同列 B1−F1 间距残差差的中位数从 −4.91 变为 −4.80 px。替换带心读法只能解释其中约 0.11 px。在取得同范围横向斜率的 4 次 Chen 曝光中，B1 与围挡中位数分别为 +1.39、−4.82 px/1000 px。Okada 的 5 次为 +0.91、−3.45。匹配原画中可见徽标，未量到同帧完整的矩形广告外竖边。
- 下面两项取五组匹配的绝对中位数，单位 px。第一项比较左右两圈中点残差的差，第二项比较同列冰线与第一圈中点残差的差。固定 F1、F2 半径。八组较宽松匹配有重叠，联合试算下两项分别从 1.88 降到 0.28、4.51 降到 2.05。

| 相机试算 | F1−F2 | B1−F1 |
|---|---:|---:|
| 连续 PTZ 对照 | 1.81 | 4.91 |
| 只按 B1 调横滚 | 1.82 | 4.88 |
| 只按围挡调横滚 | 0.89 | 5.01 |
| 高度、入瞳、纵横比、世界 X、横滚 | 0.13 | 2.11 |
| 再加读出时间 | 0.14 | 2.12 |
| 再加切向畸变，联合试算 | 0.24 | 2.34 |
| 联合试算并限制各材料尾部误差 | 1.38 | 4.85 |

### 七套节目复验

93 个镜头沿用全部 21,313,739 行原始观测及 195,185 行新增读数，零留出。复核 59,727 个原生曝光和 59,634 个镜头内中点。27 个副机镜头重建连续 PTZ 响应并复现对照。只在同列间距曝光至少 8 次的 Okada Mei S06、Jin Shuxian S06/S15、Chen Xi Jin S14、Nayeon Ko S04 试调。Okada Mei S06、Jin Shuxian S06、Nayeon Ko S04 各有 1 行失交，比较采用共同有效行。联合试算相对对照的探针最大位移为曝光 8.57 px、中点 8.79 px。

下表为各节目所有机位中能测得 B1−F1 同列间距的曝光，绝对误差 P95，单位 px。前三套保持对照。最后一列是单独按 B1 横移筛选的配对数。

| 节目 | 间距曝光 | 对照 | 联合 | 限制尾部 | 横移配对 |
|---|---:|---:|---:|---:|---:|
| Stefania | 13 | 1.69 | 1.69 | 1.69 | 25 |
| Inga | 8 | 1.79 | 1.79 | 1.79 | 7 |
| Jurka | 2 | 1.85 | 1.85 | 1.85 | 9 |
| Okada Mei | 76 | 3.66 | 2.49 | 3.62 | 56 |
| Jin Shuxian | 119 | 8.36 | 3.83 | 6.02 | 64 |
| Chen Xi Jin | 40 | 8.80 | 5.24 | 8.67 | 27 |
| Nayeon Ko | 20 | 3.83 | 2.51 | 3.69 | 28 |

副机 253 次同列间距 P95 从 8.37 降至 4.81 px，40 次双圈相对误差从 2.01 降至 0.79 px。但 F1 中点 444 次从 4.72 升至 5.55，F2 中点 80 次从 5.09 升至 7.29，原始围挡从 4.53 升至 5.31，广告从 5.31 升至 5.38 px。Chen S14 的 F2 中点从 6.76 升至 9.12 px。限制各镜头各材料尾部后，副机同列间距仍达 7.98 px。194 次同范围 B1 与围挡的斜率差 P95 从 6.19 变至 5.92 px/1000 px。保留原参数。

### Jin Shuxian S15 的高度反向

[PTS 1618944 同位置原画](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse/local_height.jpg>) · [各位置高度与阈值](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse/heights.csv>) · [其他窗口仍反向的四例](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse/conflicts.jpg>)。

在广告上下读点中间的同一个围挡位置，重新读取蓝色压条和底沿。共检查 8,351 个位置，3,277 个同时通过宽、窄窗口，取边差绝对值 P95 为 0.004 px。以 PTS 1618944 为例，广告高度残差 +1.00 px，全画面围挡 −2.35 px，广告所在位置的围挡 +2.39 px。

- S15 有 B1、F1 且可作两种比较的 17 次曝光，广告高度残差中位数 +1.16 px，围挡全画面 −2.69 px，同位置 +2.87 px。默认取边时反向从 14 次减至 1 次。取边比例改为 0.40、0.49、0.60，同一批位置的围挡中位数分别为 +4.79、+2.82、+0.27 px。13 次稳定同向，另 4 次对阈值敏感，原片 PTS 1618176、1618944、1620736、1620992。按高度比例扣除广告残差后仍余 +1.56 px。
- 副机同列间距窗口的 132 组可比读数，默认反向从 15 组减至 2 组，125 组稳定同向、6 组敏感、1 组位置不足。扩展到各机位全部窗口，有 4 组在三个阈值下仍反向，各仅 3 个共同位置。分别为 Jurka S05 PTS 1054976 的 Ad3、Nayeon Ko S04 PTS 695552 和 695808 的 Ad14、S06 PTS 1391104 的 Ad15。

### Ad14 两侧倾斜

[主机与副机原画](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse/ad14.jpg>) · [左右边与投影](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse/uprights.jpg>) · [逐曝光竖边](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse/uprights.csv>)。自上向下，原画相对投影越向右偏记为正。全部广告得到 961 次有效竖边读数。Ad14 右侧 197 次中 194 次为正，Inga S09 主机 75/75，Jin Shuxian S06 和 S15 副机分别为 30/33、52/52，Chen Xi Jin S14 为 6/6，Okada Mei S06 为 9/9，Nayeon Ko S04 为 22/22。相邻曝光具有相关性。

Jin Shuxian S06 同时能读到两边的 23 次曝光，右减左的斜率中位数为 +25.96 px/1000 px，联合试算仍为 +25.90。改用两种半高窗口为 +26.60 与 +27.18。Inga S09 右边中位数 +25.73，左边 19 次均为负。把右边偏差全部归给广告面内位移，按局部投影导数外推全高，[各镜头等效偏移](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/transverse/ad14_shear.csv>)中位数约 18–37 mm。该换算对读边和表面模型敏感，不用于登记安装尺寸。

**下一步** 固定相机和冰面，先比较 Inga S09、Jin Shuxian S06/S15 中 Ad14 的上下边、内部印刷特征、接缝与邻板 Ad15。跟踪右边偏差是否延伸到内部，区分读边干扰、印刷轮廓和围挡表面倾斜，再决定是否试调安装参数。继续单独保留 B1−F1 的景深误差。


## Ad14 弯角板的局部倾斜与安装试算

**继续使用 `lane4_side_1118` 和各节目现有相机。** 偏差集中在 Ad14 所在弯角的一部分。右沿、版内大图形和广告上下白边的围挡接缝一起向右偏，靠左的外沿和二维码左框方向相反。原画更支持局部围挡或贴装形态的影响。整板平移、转动解释不了这些差异。未调整 Ad1 共用模板、Ad14 安装、PTZ 或冰面。

[实际剖面与局部试算对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel/comparison.jpg>) · [Inga S09 原画 PTS 2445056](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel/inga_gurgenidze_sp_s09_422.jpg>) · [Jin Shuxian S15 原画 PTS 1603584](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel/nearjin_shuxian_sp_s15_64.jpg>) · [全场回放原画 PTS 19464704](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel/19464704.jpg>)。前两套的节目原片时基为 1/12800，全场为 1/15360。对照图黄线为连续 PTZ 对照，青点为原画亮度实测，红线为局部试算。第三列显示倾斜改善后仍有整体横移，第四列保留二维码左框退化。

### 先排查读边、运动与共享模板

[覆盖](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel/coverage.csv>) · [各边读数及失败数量](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel/edges.csv>) · [同曝光对比](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel/pairs.csv>) · [同机位与近似尺度配对](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel/matched.csv>) · [内部字组](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel/letters.csv>) · [回放复测](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel/broadcast.csv>)。

- 在七套节目全片筛查 93 个镜头，固定工作相机和上轮连续 PTZ 对照。按外竖边的可见跨度选择 893 次 Ad14 曝光，另按连续可见段抽取 1,553 次 Ad1 对照。Jurka 没有合格的 Ad14 直接读数，提供了 Ad1 对照。端机没有满足高度要求的 Ad14 外竖边。回放另查 6 段未使用的比赛窗口，340 次曝光中 335 次可搜索。
- Ad14 右沿 345 次有效读数中 343 次自上向下越来越偏右，主机 156/156，副机 187/189。即使局部水平速度绝对值不超过 3 px/曝光，59 次也都为正。单独从原片色度寻边，在 261 次可比曝光中 243 次为正。同组亮度和色度斜率中位数为 +27.43、+21.78 px/1000 px。全场回放 5 段可读右沿，232/232 为正。
- 123 次同帧能读到左右两侧，右减左斜率中位数 +31.48 px/1000 px。共用模板的 Ad1 有 402 次同帧左右读数，仅 +0.15。同机位类别、局部投影尺度和水平速度相近的 133 对右沿，Ad14 为 +26.19，Ad1 约 0。相邻曝光相关，这些次数表示复现范围。
- 右侧手机大外轮廓与 Ad1 在 97 对同类视角下比较，90 对的 Ad14 全高等效斜率更大。对比两行大字，Ad14 的 ONE 相对 ALL 向右多偏约 18.4 mm，APP 相对 SKA 多偏约 19.1 mm，均已扣除 Ad1 的同项中位数。字组横向位置不同，换算包含位置与尺度因素。手机外轮廓仅用于比较，两份安装的手机角度不设为已知竖直。没有使用二维码细格或手机界面细节拟合。

### 偏差分布

以下为原画相对于投影的有符号斜率中位数，单位 px/1000 px。沿竖边自上而下，向右为正。接缝只读白色围挡中的暗槽。中间接缝上、下各至少三个有效位置，印刷内部未计入接缝。

| 位置 | 节目次数 | 节目斜率 | 全场补充次数 | 全场斜率 |
|---|---:|---:|---:|---:|
| 左外沿 | 286 | −3.85 | 90 | −4.78 |
| 二维码左框 | 308 | −7.84 | 112 | −10.28 |
| 二维码右框 | 386 | +23.51 | 148 | +23.30 |
| 广告中部上下白边的接缝 | 232 | +24.03 | 192 | +23.96 |
| 右外沿 | 345 | +27.12 | 232 | +26.22 |
| 右侧白板接缝，靠 Ad13 | 60 | +9.41 | 31 | +4.98 |

同一曝光内比较，右沿减中部接缝在节目 99 对中为 +0.72，全场 142 对为 +0.23。再往右到白板接缝，斜率明显减小。二维码右框减左框在节目 297 对中为 +31.21，全场 112 对为 +32.89。位置变化集中在二维码附近，但此处的接缝没有取得足够上下对应读数，尚不能锁定实际分界。Ad15 在左侧，投影极斜，台席遮挡明显。[Chen Xi Jin S14 原画 PTS 1974528](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel/nearchen_xi_jin_sp_s14_1379.jpg>)能看到遮挡。49 次有可搜索剖面，未取得完整可靠的 Ad15 右沿，保留缺测。

### 固定相机试算

[各节目、镜头及材料误差](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel/metrics.csv>) · [逐曝光与中点检查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel/clock.csv>) · [参数与完整性记录](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel/summary.json>)。以原画四边估计整板安装。另由外沿的斜率换算，按镜头平衡后，两侧沿围挡切向的全高等效位移分别约 −6.8、+27.5 mm。如果只靠整板转动修正右沿，需要让 5.00 m 长的水平边两端相对升降约 187 mm。实际覆盖超过八成宽度的上、下边，等效高差绝对中位数分别为 6.6 和 6.4 mm。四边联合最优转动折算到竖边仅 0.57 mm。

下表单位 px。首列为 345 次右沿实测在各自可见高度上，水平误差变化的绝对中位数。其余三列用节目工作相机复投当前版本的原始点。局部试算以二维码两侧为过渡范围，保持广告中高处不动。法向试算的位移沿围挡法线，模拟局部板面倾斜。两者均为诊断假设。

| 试算 | 右沿上下错位 | 右沿原始点 P95 | 二维码外框原始点 P95 | Ad14 原始点 P95 |
|---|---:|---:|---:|---:|
| 对照 | 4.05 | 5.67 | 8.50 | 5.80 |
| 整板平移与转动 | 3.96 | 5.76 | 8.47 | 5.96 |
| 统一水平剪切 | 2.41 | 5.24 | 8.49 | 5.70 |
| 全宽线性变化 | 0.74 | 5.13 | 8.50 | 5.68 |
| 局部切向修正 | 0.74 | 5.13 | 8.73 | 5.55 |
| 局部法向修正 | 0.67 | 5.12 | 9.05 | 5.51 |

- 局部切向试算下，Inga S09 右沿上下错位中位数 2.89 → 0.37，Jin Shuxian S06 为 2.43 → 1.43，S15 为 5.50 → 1.41。全部右沿错位 P95 从 8.72 降至 3.93。二维码左框同项 P95 从 2.83 升至 3.29。整板安装试算还使字形原始点 P95 从 6.41 升到 7.16。
- 工作相机下，局部切向试算复投全部 64,720 行当前 Ad14 观测。各节目 Ad14 整体 P95 分别为 Stefania 2.03 → 1.94、Inga 3.45 → 3.40、Okada Mei 4.33 → 4.21、Jin Shuxian 6.36 → 6.13、Chen Xi Jin 7.23 → 7.08、Nayeon Ko 5.19 → 4.81。保留局部退化。七套节目共有 59,727 个原生曝光、59,634 个镜头内中点，分别有 1,097、1,093 个时刻至少一个面板探针落入画内。相机和其余场地不动。
- 现有主机和副机看右沿的方位接近。面内横移和法向位移都能减小右边倾斜，不能据此认定实体板面发生了约 30 mm 位移。暂不升级参数。下一步优先利用二维码旁接缝在上压条、白边和下沿的延续关系，找与现有视向差异更大的原画，分开检验板面折角与印刷贴装，并把二维码左右框分别纳入验收。

复现时在同一 `ptz-experiment` 命令使用 `--stage house-panel --resume`。本轮新增约 19.4 MiB。[指标和测量定义](../../docs/PTZ_EXPERIMENT.md#弯角广告外框版内图形与接缝--house-panel)。


## Ad14 接缝、二维码白框与连续 PTZ 联合试算

**保留 `lane4_side_1118` 和七套节目工作相机。** 右外沿偏斜能跨节目复现。接缝两侧分别估计倾斜后右外沿明显改善，二维码左框在快速横摇时退化。横摇会把白框量宽，需先改进原画取边。

[打开原画和可筛选的复核页](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/joint_panel/review.html>) · [原片三帧对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/joint_panel/inspect/s15.png>) · [接缝原画](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/joint_panel/inspect/seams.png>) · [逐节目和镜头的测量表](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/joint_panel/metrics.csv>) · [回放六段](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/joint_panel/extra.csv>) · [参数与完整性记录](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/joint_panel/summary.json>)

### 接缝证据

在 9 个镜头的 518 个原生曝光上检查二维码右侧的围挡。蓝条台阶 300 次有效，下白边暗槽 379 次，黄条附近 254 次。蓝条与下白边同时有效 256 次，242 次下白边在右侧。横移低于 5 px/曝光的 101 次全部向右，中位差按展开面投影换算为 28.21 mm。下白边与黄条的 254 次共同读数，横向差绝对中位数 0.50 px。上白边 418 次可查，未得到可靠的连续暗缝。不能据上下两点把整条缝绑定为同一物理站位。

将压条至下白边的连线换算到广告高度，扣除已登记版面转角。在慢速同曝光的各自交集上，左外沿、二维码左框、二维码右框、右外沿相对此连线的倾斜残差中位数依次为 −35.86、−46.94、+10.05、−4.29 mm。右外沿与连线最接近。不同高度的表面深度仍可能不同。

另扫全场回放代理片 58,680 个时刻，排除七套节目后目检 213 张候选。宽视角候选包含对面 Ad1 和插播画面，没找到能确认的更大视角差。另六段只用此前已定位的原片和对应相机。切向与法向一起放开的试算条件数约 1,861，物理折角与贴装形变仍难分开。

### 联合求解与复投

七套节目 93 个镜头，共 21,313,739 行原有观测及此前补充的 195,185 行。Ad14 有 6 套节目、10 个镜头、64,720 行当前版观测。Inga S09 另有 13,447 行旧版观测，旧版二维码顶点相对当前版最大坐标差 16.52 mm，分版保留。新增 1,325 个曝光内竖边差分项。Jurka 没有直接 Ad14 观测，其相机沿用连续对照。检查 59,727 个原生曝光和 59,634 个镜头内中点，其中广告探针在画内的时刻为 1,097 和 1,093 个。

下表为绝对误差 P95，单位 px。前三列衡量各竖边在可见高度内的上下错位，后两列为原始点的复投误差。

| 模型 | 右外沿 | QR 右框 | QR 左框 | 全部 Ad14 | QR 四边合计 |
|---|---:|---:|---:|---:|---:|
| 节目工作相机 | 8.72 | 7.60 | 2.83 | 5.80 | 8.50 |
| 连续相机对照 | 8.72 | 7.60 | 2.83 | 5.72 | 8.55 |
| 仅 PTZ | 8.72 | 7.60 | 2.83 | 5.72 | 8.55 |
| 整板渐变 | 4.74 | 6.03 | 3.10 | 5.58 | 8.43 |
| 分区切向 | 4.21 | 4.47 | 3.46 | 5.49 | 8.37 |
| 分区加渐变 | 5.18 | 3.56 | 3.47 | 5.46 | 8.57 |
| 分区法向 | 5.38 | 3.67 | 3.42 | 5.45 | 8.64 |
| 切向与法向 | 5.69 | 3.72 | 3.41 | 5.44 | 8.71 |
| 分区加安装量 | 4.04 | 4.29 | 3.46 | 5.62 | 9.54 |

分区切向试算的全高等效剪切为左 −8.53、右 +23.22 mm。相对连续对照，右外沿错位中位数 4.05 → 0.77 px。六套节目 Ad14 原始点 P95 分别为 Stefania 1.97 → 1.90、Inga 3.46 → 3.38、Okada Mei 4.53 → 4.40、Jin Shuxian 6.30 → 6.03、Chen Xi Jin 7.37 → 7.18、Nayeon Ko 5.24 → 4.62。Okada Mei 工作相机为 4.33 px，仍优于此次分区试算。旧版 Ad14 为 12.40 → 12.36 px。受影响镜头的冰面、围挡、其他印刷原始行 P95 分别保持在 7.38、5.03、4.88 px。相机探针在曝光及中点的最大变化分别为 0.195、0.194 px。

二维码原始点四边合计改善，单独看左右竖边却分别从 10.59 变为 10.64、从 6.40 变为 6.57 px。另六段回放的右外沿、二维码右框和左框上下错位 P95 分别为 5.13 → 2.26、2.36 → 1.06、1.35 → 0.92 px。节目右框和左框的退化需单独查原始取点。

### 运动模糊与复核边界

原画二维码左框上下错位在慢速段（横移小于 5 px/曝光）为 1.60 → 0.97 px，在快速段（至少 15 px/曝光）为 3.62 → 4.36 px，均为 P95。快速段能用色差独立复核左框的只有 1 次。对慢速原片的 Y 剖面施加 17 px 对称水平积分，在各自共同有效的 82 次左框和 75 次右框上，梯度峰中位移动 −5.46 和 +5.27 px。

[框宽变化和位移试验](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/joint_panel/width.csv>)按同镜头、两侧独立匹配。261 对同时有梯度和剖面读数。其中 40 对快速横摇曝光相对参照帧的框宽变化绝对中位数为 9.55 → 0.59 px，P95 为 18.51 → 2.93 px。保留全部反向检查失败。另有 26 对只有剖面读数，32 对尺度变化过大。对 287 次有效剖面施加已知 +6 px 框宽变化，13 次回收误差超过 1 px，其中 9 次在 Jin Shuxian S15。该镜头原片 PTS 1596672（02:04.740）只测回 0.01 px，PTS 1598720（02:04.900）测回 5.95 px，参照为 PTS 1604864（02:05.380）。剖面读数仅用于相对运动复核，未替换原始行。

复现使用 `ptz-experiment --stage house-panel-joint --resume` 及此前相同的赛事、场地和输出参数。[测量和方程说明](../../docs/PTZ_EXPERIMENT.md#广告接缝取边与连续-ptz-联合试算--house-panel-joint)。下一步先解决快速横摇中对已知位移响应失真的曝光，核查旧版和当前版白框的绝对边界，再判断能否将复核结果用于联合求解。


## 2026-12-15　Ad14 快速横摇、历史取点和连续相机

**继续使用 `lane4_side_1118` 与各节目现用相机，保留 Ad14 的原始安装参数。** 新方法可用于相对位移复核。分区剪切试算中，二维码左白框的原画上下错位仍有退化。[原片与数据总览](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_motion/review.html>) · [测量与方程](../../docs/PTZ_EXPERIMENT.md#运动模糊下的广告竖边与材料复核--house-panel-motion) · [赛事配置](ptz_panel_motion.json)。

### Inga S09 的旧搜索范围

[原画与搜索范围](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_motion/window.png>)取自 PTS 2469376（03:12.920）。旧右框记录 137620 的搜索中心 x = 202.07，旧读点在 200.21，亮度、色差及慢速参照得到的同高度边界分别在 213.00、212.80 和 213.01 px。横向局部搜索够不到这一条边。左框记录反复选中广告蓝底外沿，右框有些记录落在二维码内部。

[旧读点来源](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/inga_gurgenidze_sp/fit_1210/read_native_material.py>)对这批印刷读点先在预计位置附近取绝对梯度峰，半高位置离种子须在 5 px 内。同路径同站位按跨帧多数决定明暗方向。错误边界也可能长期稳定。按原始整数 PTS、路径、UV 和来源摘要，回查到 1,201 条旧版白框竖边的初始搜索记录。下表按两通道都能读出且位置相差不超过 1.5 px 的交集验收，覆盖 64 次曝光。

| 白框 | 有旧搜索记录 | 两通道一致 | 旧搜索范围无法到达 | 原读点距两种读数均超过 5 px | 搜索中心到亮度边垂距中位数 |
|---|---:|---:|---:|---:|---:|
| 左 | 1,128 | 537 | 537 | 537 | 10.48 px |
| 右 | 73 | 52 | 52 | 44 | 10.56 px |

[逐点交叉核对](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_motion/cross.csv>)另留 612 条未能双通道确认的旧搜索记录。按同一原片的明暗方向、蓝色增强和竖直重复另查[广告外沿](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_motion/identity.csv>)，共 85 次曝光 1,136 条疑似外沿记录。其中 Inga S09 旧版 1,070 条、当前版 41 条，Stefania S08 当前版 25 条。固定工作相机、保持原像素，横向差值绝对中位数分别为白框 12.01、10.55、10.46 px，外沿 0.74、0.44、0.98 px。外沿距离参与提名，两个检查的行有重叠。原始行、站位保护与权重均保留，未把这批记录改绑成外沿。

### 快速横摇与跨节目检验

相同的 287 对 Ad14 剖面、相同的参照曝光，[+6 px 框宽试验](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_motion/qr.csv>)的超 1 px 失败从 13 次降为 0。另测 −6 和 +5.75 px，最大误差分别为 0.52 和 0.80 px。Jin Shuxian S15 的 PTS 1596672（02:04.740）从仅测回 +0.009 变为 +5.762 px。40 对三种方法均有读数的快速横摇，原片相对框宽变化绝对值 P95 为梯度 18.51、上轮 2.93、本轮 1.03 px。新旧剖面法中位数 0.61 和 0.59 px，改善集中在尾部。另一份同版广告 Ad1 的 498 对中 497 对通过整数检查。Jurka S03 的 PTS 796416 单端不稳定，S06 的 PTS 1429248 相对框宽仍差 6.35 px。

[七套节目、14 幅广告竖边](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_motion/sides.csv>)有 75,171 次画内候选，32,634 次找到同镜慢速参照，32,413 次通过整数检查。其中按实际印刷范围补测的 Ad5、Ad18、Ad19 各通过 1,838、86、289 次。非整数检查另有 107 次可疑。快速段 3,128 次同时有亮暗中点和两种位置值，保留未通过位移检查的读数。与中点的绝对差 P95 从 4.58 降到 1.19 px，七套节目均改善。慢速段从 0.173 变为 0.177 px。Ad18 没有独立中点。

### 共同场地和连续 PTZ 试算

[联合试算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_motion/metrics.csv>)保留七套 93 镜头的 21,313,739 条原始行、195,185 条已有增量、1,325 个原生竖边倾斜约束，加入 914 组 Ad14 相对位移。现版有 6 套节目 64,720 条 Ad14 原始行，旧档 13,447 条。Jurka 参与全片与同版 Ad1 复核。全部 59,727 次曝光和 59,634 个镜头内中点复投。分区剪切左 −8.89、右 +22.69 mm，比较如下。

| 绝对误差 P95（px） | 连续 PTZ 对照 | 分区剪切试算 |
|---|---:|---:|
| 右外沿上下错位 | 8.718 | 4.316 |
| 右白框上下错位 | 7.596 | 4.545 |
| 左白框上下错位 | 2.834 | 3.461 |
| Ad14 当前原始点 | 5.717 | 5.480 |
| 左白框当前原始点 | 10.586 | 10.628 |
| 右白框当前原始点 | 6.403 | 6.509 |

受影响镜头中冰面、围挡及其他广告 P95 维持在 7.38、5.03、4.88 px。相机探针最大变化在曝光和帧间中点分别为 0.248、0.243 px。额外六段回放的右外沿、右白框、左白框上下错位 P95 分别为 5.13 → 2.34、2.36 → 1.08、1.35 → 0.90 px。Okada Mei 现用相机的 Ad14 原始点 P95 为 4.33 px，优于试算的 4.41 px。旧搜索范围错误无法解释全部退化。

在仓库根目录使用已有的 GPU Python 环境复现。复跑已有结果时可将新增 NPZ 预算设为 0。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment --spec events/ankara_2026/ptz_experiment.json --house-fit events/ankara_2026/ptz_house_print.json --out events/ankara_2026/qa/house_print_1214 --stage house-panel-motion --resume --workers 4 --max-new-npz-gib 0.05
```

下一步优先从真实材料边界重新定位旧搜索不可达的白框及邻近印刷，核对有界搜索、显式人工确认和原始权重的来源，检查新旧读点重复，再与本轮同口径联解比较。


## 2026-12-15　Ad14 原画复读与跨版材料改绑

**保留 `lane4_side_1118`、现有节目相机及 Ad14 安装参数。** 本轮已在试算中恢复旧搜索范围之外的白框并修正相邻印刷误配。现用版白框的绝对位置改善。快速横摇时左白框倾斜仍有退化，暂缓升级共同参数。

[原画和分步结果](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_recovery/review.html>) · [逐点记录](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_recovery/recovery.csv>) · [共同求解](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_recovery/metrics.csv>) · [方法说明](../../docs/PTZ_EXPERIMENT.md#旧搜索范围印刷改绑与同源复读--house-panel-recovery)

### 错误来源与处理

- Inga S09 以 R20 相机和 1210 版印刷重放 8,440 个旧搜索中心，逐条坐标与原档一致。同站位只换现用相机，左右框横坐标变化中位数为 +10.90 和 +10.84 px。再换 1118 印刷模板，相应变化为 −0.79 和 −0.17 px。原来的 5 px 接收半径会把附近长期稳定的错误边缘当作目标。
- [同一曝光的原画对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_recovery/review0.png>)见 Inga S09 PTS 2469376（03:12.920）。旧版标作白框左边的点实际落在蓝底外沿，部分右框点在二维码内部。另一处旧版标作中间手机左边框的点落在左侧白色手机屏幕右沿。
- 2,172 条待查记录中，在试算中改绑 2,011 条自动读点。1,113 条改为广告左外沿，包括 Inga 旧版 1,058、当前版 37、Stefania 当前版 18。898 条改为手机白屏右沿。保留原始像素和原始行号。另外 81 条左框和 7 条手机边缘未达到改绑条件。二维码右框内部有冲突的旧像素保留正权重。
- Inga 旧窗口无法覆盖的 589 条全部在原画重新读到白框。其中 550 条通过宽剖面，39 条由两条拟合线辅助定位并核实窄白边内外亮度变化。另外 409 条有同帧不同高度与相邻曝光支持。998 条复读中 239 条因像素重合未重复加入，759 条进入联解。771 条改绑记录与其他同路径读点重合，合计 1,660 条记录共享原精度预算。

### 同一原片位置的分步验收

下表为 Inga S09 同一批曝光、同一图像高度的色差边界法向残差 P95，单位 px。每列都重新联合求解。最后一列仅将新增白框像素切换到现用模板，档案原始点仍使用各自版本。

| 复投对象 | 行数 | 上轮分区 | 仅改绑 | 再加复读 | 再共享权重 | 新增用现版 |
|---|---:|---:|---:|---:|---:|---:|
| 1118 左白框 | 537 | 1.460 | 0.842 | 0.831 | 0.853 | 0.844 |
| 1118 右白框 | 52 | 2.361 | 2.042 | 1.940 | 1.940 | 1.936 |
| 1210 左白框 | 537 | 0.792 | 1.338 | 1.322 | 1.340 | 1.363 |
| 1210 右白框 | 52 | 2.169 | 1.863 | 1.804 | 1.804 | 1.799 |

1118 左框绝对中位数由 0.795 降至 0.261 px，右框由 0.737 升至 0.912 px。898 条手机边缘在上轮相机和几何下改绑前后 P95 为 13.78、2.36 px，本轮联解后为 1.80 px。Inga 旧版 13,447 条 Ad14 原始点按原标签复投，本轮 P95 为 12.90 px，按调整后的材料归类为 8.78 px。不同材料口径分开查阅[分步验收](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_recovery/checks.csv>)和[各点集重算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_recovery/effective.csv>)。

### 七套节目

保留 21,313,739 条原始观测、195,185 条上游补充、1,325 条倾斜约束和 914 组相对约束。93 镜头、59,727 次曝光、59,634 个帧间中点全部复投，曝光和帧间的相机探针最大变化均约 0.468 px。六套节目有 Ad14 原始点，Jurka 参与全片时钟和探针核对。受影响镜头的冰面、围挡和其他广告原始点 P95 为 7.38、5.03、4.88 px。

分区剪切试算左 −10.27、右 +23.49 mm。与上轮同模型比较，右外沿上下错位 P95 为 4.32 → 4.20 px，右白框 4.54 → 4.43 px，左白框 3.46 → 3.54 px。额外六段回放的右外沿、右白框、左白框相对连续对照分别为 5.13 → 2.22、2.36 → 1.04、1.35 → 0.83 px。Okada Mei 当前工作相机的 Ad14 原始点 P95 仍优于联解候选（4.33、4.40 px）。

308 次可测左框倾斜的节目曝光中有 17 次上下错位至少 3.5 px，分别在 Jin Shuxian S15（9）、Chen Xi Jin S14（5）和 Nayeon Ko S04（3）。[三个原片示例](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_recovery/exception.png>)中最大值为 Nayeon Ko S04，PTS 704000（00:55.000），7.72 px。下一步优先复核这三段的横向模糊，按相同高度和跨度检查蓝色过渡、白框和二维码内部笔画的倾斜。

复现沿用上一节的 `--spec`、`--house-fit`、`--out` 和 `--resume`，阶段换为 `--stage house-panel-recovery`。配置见 [ptz_panel_recovery.json](ptz_panel_recovery.json)。初轮与本轮合计新增约 11.3 MiB。


## 2026-12-15　Ad14 横摇时的白框与副机逐行读出

**保留 `lane4_side_1118`、现有节目相机与 Ad14 安装参数。** 横摇时的上下相对运动支持继续试验副机读出时间。单独调整旧亮度取边精度没有解决异常。共同读出时间候选会损害部分冰线与广告位置，本轮未登记。

[25 次异常曝光与原画](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_blur/review.html>) · [左右侧复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_blur/pixels.csv>) · [共同求解](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_blur/metrics.csv>) · [其他广告竖边](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_blur/outside.csv>) · [方法](../../docs/PTZ_EXPERIMENT.md#横摇拖影与副机读出时间--house-panel-blur)

### 相机和取边的区别

- 旧副机读出时间跨节目从 1.51 到 15.04 ms。剔除 Ad14 后，其他广告共 16 镜、2,502 组快速横摇竖边。在 0 至 19 ms 的整数网格中，按样本数加权的各镜误差中位数在 15 ms 最小。回代连续 PTZ 后，此指标从 0.276 降到 0.155 px。Jurka 从 0.214 到 0.216 px，只有其他广告支持，未测得 Ad14 原始点。
- 5 个镜头中检查了 134 次曝光的 242 侧白框，其中左侧 108 次。比较清晰参考帧和目标帧，内部图案与边缘区域分别测量上下相对运动。左侧纹理运动残差 P95 从 3.06 降至 1.11 px，边缘区域从 3.52 降至 1.25 px。242 侧中有 122 侧通过复核并在试算中调整附加倾斜权重，91 侧存在色差与亮度冲突，其余 29 侧在第二参考、两区域一致性或对侧复核处未通过。
- 上轮 17 次左框异常中，3 次有可复核的左侧色差，10 次由另一侧与纹理支持。Jin Shuxian S15 开头两次的内部与边缘测量有分歧。Chen Xi Jin S14 PTS 1984512 第二参考未通过，Nayeon Ko S04 PTS 709632 双侧有分歧。只加模拟拖影、固定倾斜，17 次中 12 次能重跑原拟合，倾斜变化均不超过 0.40 px。
- Nayeon Ko S04 PTS 704000（00:55.000）原梯度错位 7.72 px，试用 15 ms 后仍为 6.56 px。以同镜头 PTS 706816 的实测倾斜为零点，内部和边缘配准推断的剩余量分别 −0.63、+0.25 px。模拟拖影只能找回 6 个峰，未通过 8 点验收。该曝光保留原始异常与色差缺测。

### 七套节目与六段回放

下表是上下横向错位绝对值 P95，单位为原片像素。后三项均相对上轮恢复材料后的分区剪切联解，只改所列因素，重新回代连续 PTZ。

| 方案 | 左白框 | 右白框 | 左外沿 | 右外沿 | 左白框至少 3.5 px |
|---|---:|---:|---:|---:|---:|
| 工作相机与原几何 | 2.83 | 7.60 | 4.43 | 8.72 | 4 / 308 |
| 上轮联解 | 3.54 | 4.43 | 4.26 | 4.20 | 17 / 308 |
| 只调取边权重 | 3.59 | 4.43 | 4.23 | 4.20 | 17 / 308 |
| 只改副机读出时间 | 3.39 | 2.60 | 2.71 | 3.68 | 14 / 308 |
| 两项一起改 | 3.46 | 2.60 | 2.69 | 3.68 | 15 / 308 |

只改副机读出时间的分区剪切候选为左 −11.66、右 +24.49 mm。上轮 17 次的绝对中位数从 3.93 降至 1.92 px。原有的 Jin Shuxian 9 次全部降到 3.5 px 以下，Chen Xi Jin 5 次中剩 3 次，Nayeon Ko 3 次均仍超线。另增 8 次，三段分别为 3、2、3 次。额外六段回放固定各自相机，左白框 0.83 → 0.75、右白框 1.04 → 0.99、左外沿 0.51 → 0.54、右外沿 2.22 → 2.09 px。

- [分项复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_blur/focus.csv>)中，Inga S08 的 94,322 个冰面原始点 P95 为 7.74 → 8.14 px，R3 外圈 9.73 → 10.48 px。Chen Xi Jin S14 的 10,281 个 Ad14 原始点 7.17 → 7.44 px，其中 717 个左外沿点 7.31 → 9.02 px。复核页附两处原画。七套节目 93 镜，沿用 21,313,739 条来源记录及上游权重、195,185 条上游补充和 759 条白框新增读数。验收 59,727 次曝光、59,634 个帧间中点。
- [Jin Shuxian S22 右外沿](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_blur/terminal.jpg>)另查全部 18 个点。在原始高度读取 7 行亮度中位数，要求右方连续 27 px 接近白墙亮度，再求半高交点。前 14 点与复读相差至多 0.38 px，PTS 1970944 和 1971456 的 4 个旧点在手机图案上，与真实外沿相差 72.21–73.99 px。18 处新读数均位于工作投影右边，范围 16.44–22.67 px，中位 19.67 px。见[逐点记录](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_blur/terminal.csv>)。这项补充原画核验未进入上述联解。

复现用 `--stage house-panel-blur --resume`，其余路径同上。数值试算由公共入口生成。原画页、分项表和 S22 白墙交界另行整理。下一步优先核实 S22、S14 在视野边缘的广告外沿位置，并用同帧冰面与围挡限制行时刻和 PTZ 对绝对位置的影响。


### 副机读出、PTZ 与绝对投影联合试算

继续使用现有共同场地与工作版相机。Ad14 位置、尺寸和安装保持不变。[原片、分项试算与七套联验](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_depth/review.html>)列出了共同读出时间的四组候选及另外三个单镜诊断。数据盘输出位于 `house_print_1214/opening_joint/separation/panel_depth`，其中 `short/` 保存发现宽拖影偏差前的首轮试算。

- Jin Shuxian S22 在 PTS 1970944、1971456 共 4 个自动读数落到手机图案，向白墙重读距离 72.17–73.88 px，另 14 个保留。23 个曝光的 109 个高度按同一传感器行比较，Ad14 右沿横差 P95 从 22.70 降到 3.76 px。只调 PTZ 得到 15.30 px，加畸变为 7.57 px。画面两侧印刷整体 6.85 → 6.10 px。另有 35 个受保护的 B1 点与 C 色带实测重合，保留旧绑定和冲突记录。
- Chen Xi Jin S14 的宽拖影让短窗偏向白墙。两轮均有读数的 140 个右沿位置，工作投影从短窗 11.89 变为双端取半高 5.78 px，同一双端读数经联解降到 4.48 px。最终全部 152 条为 5.91 → 4.46 px。原有 717 个左沿点 7.46 → 8.32 px，208,662 个围挡点 5.18 → 5.58 px。
- Inga S08 的 400 条快速竖边上下差 P95 从 1.61 降至 0.88 px，R3 外圈 16,415 个原始点从工作版 9.88 升至 10.42 px。上轮对应的连续 PTZ 对照为 9.73 px。固定 15 ms 的联解为 10.60 px。
- [副机分节目结果](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_depth/secondary.csv>)覆盖七套 27 镜。按共同增量、分节目增量、固定 15 ms、保护旧点四组试算，读出时间分别为 11.158、11.451、15.000、8.875 ms。分节目增量组内，12,321 组纵向景深差 5.69 → 5.04 px，快速竖边 1.12 → 0.80 px，围挡 4.51 → 4.73 px，其他广告 5.20 → 5.38 px。共同 k1 和 24 个节目增量触及试算界限，暂缓升级。全片 93 镜、59,727 个曝光、59,634 个中点回放通过。原始 21,313,739 行完整回放，继承原材料判定和权重。
- [固定共同读出时间后的单镜对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_depth/diagnosis/comparison.csv>)保留 11.450688 ms，以各镜完整材料单独重解其余物理项和连续 PTZ。S22 右沿 2.09 px，S14 右沿 4.22 px、左沿 1.63 px，Inga S08 的 R3 外圈仍有 10.31 px。对应试算在 `diagnosis/*_refit.npz`，逐镜自由读出为 `*_single.npz`。后续重点查跨焦段镜头标定、受保护旧点与真实色带的冲突，先保持场地不动。

统一入口使用 `--stage house-panel-depth --resume`，参数和输出结构见 [PTZ 实验说明](../../docs/PTZ_EXPERIMENT.md)。封存汇总和逐镜回放为统一入口产物。原画页、两轮相同位置配对、按节目副机汇总和单镜诊断为补充分析。单镜诊断复用该模块的 `shot`、`constraints` 和 `solve([job], pool, cfg, "local", cfg["iterations"], fixed_ms=ms)`。


### 保护标签复核及副机跨焦段参数试算

统一入口使用 `--stage house-focal-transfer --resume`，本轮参数见 [复核配置](ptz_focal_transfer.json)，方法见 [PTZ 实验说明](../../docs/PTZ_EXPERIMENT.md)。[原片同步对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/focal_transfer/native_comparison.jpg>) 从左到右依次是原画局部、上轮投影、逐镜候选。为便于辨认，弱冰纹的三列采用同样的对比度拉伸。红点为原读数，蓝点和黄点为各自投影在测量法向上的位置。被否决的球门区读数只显示红点。以下数字均为绝对误差 P95，单位 px。

- Jin Shuxian S22 逐点重查 2,947 个受保护自动记录，另核对 2,350 个 C 读点。1,386 个保留原绑定，126 个在候选中重绑，1,435 个保留坐标且本轮停权。其中 310 个有围挡证据，含 166 个旧球门区读数。上轮 35 个明确冲突的 B1 点，34 个可转绑 C，一个未通过原画剖面。旧 C 对照均保留。[逐点证据](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/focal_transfer/identities.csv>) 和 [同点比较](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/focal_transfer/identification.csv>) 记录每个裁决。固定逐镜候选相机，对 75 个从 B1 转到 C 的点只改材料，40.11 → 2.48。另有 46 个 C0 点转 C、5 个转 B1。按原绑定回放全部 2,624 个 B1 点仍为 37.50。Ad14 右侧独立外沿 109 条从上轮 3.76 降至 2.06。
- [分焦段对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/focal_transfer/focal.csv>) 固定读出时间 11.450688 ms，按工作版焦距分箱。低于 3,000 px 的五镜中，继承原标定和强制共用 Brown 曲线的广告误差为 7.53 和 9.06，围挡为 6.28 和 7.24。达到 10,000 px 后，广告为 6.21 和 6.22，单独共用旋转支点升至 9.55。初始无约束镜头回归未通过最广角的画幅覆盖检查。修正初值后，共用镜头试算后两轮受覆盖边界限制，畸变步为零，其余变量继续更新。当前解支持保留逐镜标定基础。
- [原画复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/focal_transfer/focus.csv>) 中，Inga S08 的 R3 外圈 16,415 个原始点从上轮 10.42 降为 9.35，15,990 个复核通过点从 9.87 降到 8.86。斜弧仍有 11.98。Chen Xi Jin S14 近侧顶板边和远处蓝色压条同列为 `board.top`。按原材料拆开后，1,480 个顶板边为 14.17 → 8.06，106,545 个蓝条上沿为 2.81 → 2.84，100,637 个踢脚板下沿为 5.99 → 5.69。B1 为 8.77 → 8.70，F2 外沿为 8.55 → 8.67。


#### 七套节目同源回放

共 93 镜、59,727 个原始曝光、59,634 个中点。21,313,739 行原始记录全量回放，另有上游补充弧线 195,185 行。副机 27 镜合计 3,766,869 行原始记录，原始零精度项从 5,081 变为 6,348。S22 除 1,435 个试算停权的保护点外，继承无关的 8 个冰外点停权，原先 168 个保护点已停权。另消除 21 个重合的补充色带投票。零留出。其它机位复用上轮相机。906 项可直接比较的上轮原始评分和计数复现。全部七组候选全焦程投影覆盖检查通过，最终逐镜方案的最小余量为 0.2287。

[按节目汇总](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/focal_transfer/secondary.csv>) 只含副机，表内为上轮 `pooled` → 本轮 `adaptive`。前三列按原始包计分，其他广告不含 Ad14。纵向景深差按同曝光冰面和远层材料的有符号中位数之差计分，两套相机在本轮相同的 12,322 对上比较。

| 节目 | 冰面 | 围挡 | 其他广告 | 纵向景深差 |
|---|---:|---:|---:|---:|
| Stefania Gladki | 5.99 → 5.88 | 2.46 → 2.44 | 3.94 → 3.95 | 5.66 → 5.24 |
| Inga Gurgenidze | 7.47 → 7.13 | 3.61 → 3.54 | 4.03 → 4.17 | 5.74 → 5.63 |
| Jessica Jurka | 5.99 → 5.86 | 3.29 → 3.24 | 4.07 → 4.16 | 3.18 → 3.07 |
| Okada Mei | 6.33 → 6.38 | 5.40 → 5.21 | 6.99 → 6.90 | 5.46 → 5.03 |
| Jin Shuxian | 9.99 → 9.75 | 6.18 → 5.93 | 7.18 → 7.00 | 4.36 → 3.94 |
| Chen Xi Jin | 7.87 → 7.91 | 5.11 → 4.77 | 6.81 → 6.75 | 5.36 → 5.27 |
| Nayeon Ko | 11.57 → 11.54 | 5.05 → 5.07 | 6.47 → 6.63 | 3.24 → 3.01 |
| 逐点合并 | 7.29 → 7.19 | 4.73 → 4.48 | 5.38 → 5.41 | 5.04 → 4.69 |

[逐镜结果](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/focal_transfer/metrics.csv>) 中，S22 成组横截面 B1、C、B2 分别为 2.78 → 2.61、2.84 → 2.76、5.27 → 3.78。原始冰面含混读为 27.74 → 28.29，Ad14 原 18 个右沿点仍有 71.83，其中 4 个上轮已按外侧重读，原始坐标继续用于原始包回放。Inga S08 的 400 条快速竖边为 0.88 → 0.95，其他广告 3.99 → 4.19。Chen Xi Jin S14 围挡 5.58 → 5.25，纵向景深差 5.26 → 4.59，冰面 8.16 → 8.37，原广告右沿 7.17 → 8.10。S14 的近侧顶板边在同一批冰面剖面上按节目求解为 12.96，逐镜为 8.06，后者的 B1 却从 7.81 回到 8.70。

**采用决定**  维持共同场地、R3 半径、围挡、广告安装和登记相机。[逐镜候选](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/focal_transfer/solution/adaptive>) 适合继续核验。共同读出时间在 `balanced`、`matched`、`adaptive` 分别为 11.369、11.423、11.268 ms。逐镜方案共同 k1 增量到界，378 个逐镜分量中 115 个到界，涉及全部 27 镜。原始 R3 外圈从 7.75 降至 7.36，F2 外圈从 8.28 升至 8.41。暂不采用统一的绝对 Brown 系数、旋转支点或新读出时间。

[封存摘要](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/focal_transfer/summary.json>) 记录统一入口的 214 份输出文件摘要。原画对照和 `diagnosis` 为补充诊断。`bounds.csv` 给出局部增量相对先验的标准差倍数。`unprotected` 保留早期未加强广告外侧约束的试算，外圈、蓝条、顶板和踢脚板的权重增量取 9、1.5、8、12，读出 11.302 ms，S22 Ad14 右侧外沿退到 7.20。`comparison.csv` 及五套 `conditional_*` 为 S14 固定 11.369 ms 的单镜对照。`local_origin` 标出机身初值，分别使用分节目或共同增量先验。冰面取值为复核强度，围挡取值为新增精度的比例。


## 2026-12-15　副机参数到界、R3 响应与 Ad14 上方压条

**结论**　维持现有共同场地、R3、Ad14、登记相机及读出时间。新解只留作对照。先查清 Ad14 倾角与上方蓝条的相对高度，再决定几何和 PTZ 如何分配误差。

[同列原画及两种修正](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/rig_balance/gap_trials.jpg>) · [两侧原画读数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/rig_balance/gap_native.jpg>) · [重点材料对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/rig_balance/native_comparison.jpg>) · [全画幅上下文](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/rig_balance/context.jpg>) · [运行说明](../../docs/PTZ_EXPERIMENT.md#物理参数到界与原画同列复核)

### 物理参数的补偿

从 `focal_transfer/adaptive` 恢复 27 镜全部控制量和物理参数。七套节目 93 镜共回放 59,727 个原生曝光、59,634 个相邻中点，21,313,739 行原始观测和 195,185 行既有补测。副机维持上轮材料身份和准入，6,348 行原始零精度记录保留复核。上轮 1,264 个回放分组、30 个重点分组的样本数、中位数及 P95 均已复现。三个重点镜头的联合导数有限差分最大误差小于 0.000008，分量积分还原法向位移的最大差为 0.00024 px 以内。

1. 保留原目标再做六轮，378 个局部参数中仍有 115 个触界。原解的 115 项都仍受向外的净拉力，其中 22 项独立约束弱于先验，18 项属于广角项。消去 PTZ 后，径向畸变与其变焦斜率在 18 镜的响应相关绝对值大于 0.95，前向偏移与入瞳变焦量在 10 镜超过同一值。
2. 对 14 镜的 1,760 行靶圈中心和配对端点重算物理响应，原来 115 项中仍向外的降至 94 项。加入整体空间投影平滑后降至 77 项。重新求解会有其他项触界，下表按各次最终解计数。
3. 同材料、同 0.16 秒内的读点常同向偏移。按镜头估计的分数方差放大倍数中位数 27.92。用它调整整镜相对物理先验的影响后，`scaled` 的局部触界降到 39 项，共同项无触界，但共同 k1 仍在上界 6 附近的 5.96。重复测量和弱约束共同放大了补偿。
4. 若让纯辅助网格也使用逐行时钟，读出时间会降到 6.429 ms。起点处消去控制量后的读出分数总计 −124,298，辅助网格贡献 −124,746。该对照 `rays` 淘汰。去掉辅助点的直接时钟响应后，无缩放的 `spatial` 回到 11.600 ms。
5. Chen Xi Jin S14 的 `cluster` 解中，支点与 PTZ 在 F2 外圈产生的法向位移 RMS 分别为 12.8 和 10.5 px，全部分量叠加后的净位移只有 1.26 px。对 B1 则为 15.3、9.8 和 3.08 px。各项按工作解至候选的路径积分。

### 七套节目回放

表内是副机 P95，单位 px。R3、F2 为原始外圈，B1 为复核身份后的拟合行，围挡与其他广告来自完整原始包。

| 方案 | 读出 ms | 局部触界 | R3 | F2 | B1 | 围挡 | 其他广告 | 纵向景深差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 上轮 adaptive | 11.268 | 115 | 7.36 | 8.41 | 5.17 | 4.48 | 5.41 | 4.69 |
| scaled | 11.511 | 39 | 6.88 | 8.43 | 5.17 | 4.48 | 5.47 | 4.67 |
| spatial | 11.600 | 121 | 6.56 | 8.35 | 6.35 | 4.12 | 5.30 | 4.51 |
| cluster | 12.130 | 51 | 6.58 | 8.36 | 6.37 | 4.12 | 5.28 | 4.52 |

`scaled` 在七套节目副机的 R3 外圈都改善，但 Inga S08 广告整体从 4.19 升至 4.47。`cluster` 让 Inga S08 的 R3 外圈从 9.35 降到 7.82，Chen Xi Jin S14 的 B1 从 8.70 升至 10.36，Jin Shuxian S22 的 109 个 Ad14 右外沿读数从 2.06 升至 4.48。原片 02:34.040、02:34.060 的左偏可见。两个主候选的最大帧间弯曲变化也从 4.32 升至 4.40、5.08 px。

[七套副机表](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/rig_balance/secondary.csv>) · [逐镜与全片](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/rig_balance/metrics.csv>) · [原画分组](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/rig_balance/focus.csv>) · [逐材料位移](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/rig_balance/displacement.csv>) · [逐项压力](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/rig_balance/pressure.csv>) · [求解摘要](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/rig_balance/summary.json>)

### Ad14 上沿与蓝条的独立测量

先用原有站位比较相邻两段蓝条，3 套节目 109 帧中有 108 帧同向。改为同一列的三条色度过渡后，全部 93 镜中有 5 套节目、7 镜、653 个曝光提供 5,180 列读数。6 段的竖向等效间距误差中位数依次为 26.35、22.01、17.61、15.55、11.16、0.99 mm。首末两段各至少两列有效的 105 帧全部同向，其中 Inga S09 占 69 帧，Jin Shuxian S15 占 32 帧，Chen Xi Jin S14 和 Okada Mei S06 各占 2 帧。`adaptive` 至 `cluster` 对这项左右差的最大影响仅 0.043 px，主机在此诊断中始终固定工作相机。

同列相对间距拟合得到两端的高度等效修正 +33.52 和 −1.58 mm。测量覆盖版面横向的 16% 至 94%，端值为直线外推。全部分给压条时，同列间距 P95 从 9.06 降至 2.09，压条绝对误差从 8.81 降至 4.99。全部分给广告上沿时，间距也降至 2.09，但广告上沿绝对误差从 5.10 升至 9.16。两种分配都只改对应曲线，未移动整块广告或重拟合相机。

| 原片示例 | 蓝条原值 → 仅修蓝条 | 广告上沿原值 → 仅修广告 |
|---|---:|---:|
| Chen Xi Jin S14 02:33.800 | 12.68 → 3.09 | 2.99 → 13.85 |
| Jin Shuxian S15 02:04.900 | 4.93 → 6.58 | 6.92 → 4.74 |
| Inga S09 03:10.600 | 9.54 → 3.69 | 3.03 → 9.44 |
| Okada Mei S06 01:45.400 | 4.26 → 1.11 | 1.60 → 4.38 |

表中数值为各镜全部有效列的 P95，时间对应图例。下一步优先在 S15 复核蓝条上下沿、广告下沿和踢脚板，结合 S14、S09 区分共同压条轮廓、版面倾角和该镜相机姿态。避免把相对高差全写进某一条边。

[同列摘要](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/rig_balance/gap.json>) · [分区读数与绝对残差](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/rig_balance/sections_summary.csv>) · [105 帧配对](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/rig_balance/paired.csv>)。原始测量、遮挡和失败记录见 `sections.npz`。上面的原画对照、`cap_pairs.csv`、`cap_lower.csv`、`curvature.npz` 属于补充诊断。


## 2026-12-15　Ad14 上下沿、压条与 Jin Shuxian S15 冰线

**保留现用场地与相机。** `house-panel-height` 的 `surveyed` 留作围挡候选。它从工作版的物理相机和原行读出时间出发，保持横滚与广告安装参数，重算连续 PTZ 和 Ad14 附近的压条高度。蓝条宽度与踢脚板高度为辅助量。没有将单个机位的试算写入赛事几何。

### 证据范围

七套节目 93 镜共 59,727 个曝光和 59,634 个帧间中点，回放 21,313,739 条原始记录，零留出。12 镜有对应版面支持，参与联合重算，另 81 镜沿用各自的基准。2,574,839 行原求解数据外有 38,796 个同列边缘读数。原画同列共 14,914 个位置，蓝条两边和广告上沿同时可测 5,180 列，广告下沿 9,006 列，踢脚板两边 7,125 列，六条边完整 4,772 列。完整剖面来自五套节目的七个镜头。Jurka 没有对应广告的有效同列读数，Stefania 有广告观测但未读全上部三边。

| 节目 | 上部三边有效列 | 蓝条上沿 P95 工作版 → surveyed（px） |
|---|---:|---:|
| Chen Xi Jin | 385 | 13.26 → 3.82 |
| Inga Gurgenidze | 2,154 | 9.54 → 3.24 |
| Jin Shuxian | 1,778 | 6.18 → 4.02 |
| Nayeon Ko | 31 | 9.56 → 2.68 |
| Okada Mei | 832 | 4.29 → 1.09 |

五套的蓝条上沿 P95 合并从 9.10 降至 3.44 px，同列蓝条上沿到广告上沿的间距 P95 从 9.16 降至 3.07 px。左右各至少两列的 105 帧，原间距误差均为左侧较大。左右有符号差中位数从 +6.84 降至 +1.69 px。单独允许按镜横滚的 `pose` 仍为 +6.84 px。局部轮廓在不同物理相机下方向一致，`anchored` 的线性外推端值为 +30.05 和 +3.39 mm，`surveyed` 为 +31.03 和 +4.91 mm。左侧受接缝平滑过渡控制，端值不能当作实测台阶。

518 个拼缝曝光中，256 帧有蓝条转折与白板下缝，254 帧有白板下缝与黄色接缝。按 surveyed 换算，白板下缝比蓝色转折沿围挡正向偏 26.65 mm，黄色接缝与白板下缝相差 −2.77 mm。两组均为配对中位数。当前模型没有把三者锁成一条竖线。

### S15 的相对高差与横滚

原片 02:04.900，PTS 1598720。左段 176 个完整剖面的原画减上一轮 adaptive 投影中位数，按蓝条上下沿、广告上下沿、黄色上下沿排列为 −4.08、−4.48、+5.69、+4.86、−2.45、−2.32 px。同种材料的两条边移动方向接近，蓝条与广告方向相反。整体上移相机无法消除这个相对偏差。放开横滚、广告安装与轮廓的 joint 给出该镜 −3.20 mrad 横滚，广告下沿更贴，但相对工作版的独立 B1 测量恶化到 6.86 px。

| S15 的 P95（px） | 工作版 | adaptive | joint | anchored | surveyed |
|---|---:|---:|---:|---:|---:|
| 蓝条上沿到广告顶的间距 | 11.07 | 11.04 | 3.13 | 3.34 | 3.74 |
| 蓝条上沿 | 5.84 | 4.93 | 3.54 | 4.72 | 4.50 |
| 广告上沿 | 7.22 | 6.92 | 5.21 | 5.04 | 4.62 |
| 广告下沿 | 7.35 | 6.00 | 2.81 | 5.22 | 5.17 |
| 原画黄色下沿 | 8.13 | 5.70 | 6.89 | 5.88 | 5.92 |
| 原始 board.bottom | 8.70 | 8.87 | 7.86 | 8.91 | 9.23 |
| 原始 F1 外圈 | 8.45 | 6.11 | 5.61 | 6.91 | 6.49 |
| 独立 B1 带心 | 2.34 | 4.31 | 6.86 | 2.30 | 2.12 |

02:06.280 至 02:07.600，B1 有 67 帧、2,296 个原画带心。560 个同帧近邻不再重复计权，1,736 个增量读数进入后两组试算。另有 1,710 个原始 B1 观测中的 1,122 个得到法向剖面支持。S15 上部两端同帧可测 32 帧，与 B1 可测曝光仅重叠 4 帧。整镜共用一个横滚会使早段的围挡要求延续到后段。

B1 的原画复测按画幅左、中、右分开，工作版 → surveyed 分别为 2.63 → 1.73、1.47 → 2.07、1.71 → 2.40 px。补充检查把 67 帧依次分为 23、22、22 帧，选每段覆盖率均达到 75% 的固定列，两侧各须至少两列。65 帧通过。逐边在同一画面列重新求投影，左右有符号差的各段中位数为 −1.20、+0.59、+2.23 px。工作版为 −1.19、+0.59、+2.22 px。恒定横滚只能改变整体水平，仍留下随时间变号的相对偏差。

### 升级判断与复查入口

对工作版，surveyed 在活动镜头相邻曝光的最大增量步长为 0.499 px，最大中点弯曲变化为 0.028 px。仍有以下退化。

- Chen Xi Jin S14 的外部独立 Ad14 右竖边 5.91 → 6.71 px，二维码 7.72 → 8.59 px。Jin Shuxian S22 的 109 个独立右边读数从 22.70 降到 11.79 px，仍落后于 adaptive 的 2.06 px。
- Inga S09 的 13,447 条旧广告观测 12.48 → 13.52 px。五套节目均改善的指标集中在压条和相对间距，广告上沿本身有五镜退化。
- 先检验变焦、画面位置和横摇速度对 S15 左右带心差的解释力，并在 S14、S22 的原画竖边与 S09 的历史观测上交叉核查。保留现用解，暂不登记共同压条高度、广告尺寸或新的副机读出时间。

[原画围挡对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_height/board_check.png>) · [B1 左右原画对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_height/stripe_check.png>) · [验收统计](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_height/summary.json>) · [逐镜分材料误差](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_height/metrics.csv>) · [连续相机与几何参数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_height/solution/>) · [固定列补充检查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_height/stripe_fixed_columns.csv>)。围挡图按原片、工作版、surveyed 排列，绿点为实测。冰线图上方为原画放大，下方增强对比度，橙、紫、青分别为工作版、joint、surveyed。图和固定列报告用于补充复核。


## 2026-12-15　S15 横摇、B1 与原片相邻位移复核

**继续使用现有共同场地和已登记相机。** 保留 Chen Xi Jin S14 的局部修复候选。S15 的围挡纹理确实支持修正切向畸变，仍未消除 B1 左右带心差随时间变号的问题。整组升级会损伤其它镜头。

### 七套节目的覆盖范围

`house-panel-sweep` 复核 93 镜、59,727 个原片曝光和 59,634 个镜内中点，按原片时基 1/12800 校验整数 PTS，21,313,739 条原始行与 195,185 条增量行沿用父阶段登记口径。没有留出原始观测。与上轮可比的 2,043 组统计逐项复现。八镜重新求解，余下 85 镜沿用上轮对照。B1 扫描 25,815 个曝光，七套节目合计 17,020 个曝光、318,274 个带心通过自动双侧支持检查。此数包含各镜头的复测，不作为新增拟合点总量。

### Jin Shuxian S15 的两种误差

1. **围挡纹理在横摇中的相对运动。** 八镜 550 组帧对、38,092 条匹配。S15 的 76 组帧对中，垂直运动误差的横向斜率绝对值 P95 为 1.81 px/千像素。只代入联合解的行读出时间为 1.80，径向项为 1.71，切向项为 0.90。仅按纹理调整 p1 并重算 PTZ 为 0.53。初始 p1 为 −0.04339，纹理估计为 −0.00162。跨 8 帧、16 帧独立估出的增量分别为 +0.04062、+0.04119。改用远景射线时原误差仍为 1.81。
2. **B1 在相同画面列的左右相对位置。** 02:06.280 至 02:07.600 复现 67 帧中的 65 组固定列对比。左减右的分段中位数在 surveyed 中是 −1.20、+0.59、+2.23 px，纹理解为 −1.65、+0.28、+1.66，联合解为 −0.99、+0.73、+2.21。横摇、焦距、画面行和冰线物理位置在这段同步变化。在符合断面覆盖要求的 66 帧上，去掉每帧常数项后的相对残差 P95 为 1.89 px。本镜使用横摇速度可降到 1.43，焦距 1.69，画面行 1.61。用其它节目同机位估计后分别变成 2.61、2.70、2.66。用其它节目估计共同冰线平面内弯曲为 1.85，有效深度为 2.10。当前证据不支持用某条共用速度曲线或改 B1 线形来修复。

直接把 S15 的 p1 增量加到其它副机镜头，S14 和 S22 的运动斜率分别从 0.72、1.47 升至 3.27、7.61。改为七个副机活动镜头共用 p1 绝对值并各自重算 PTZ，总体斜率 P95 从 1.44 降至 0.97，B1 带心从 4.20 升到 4.23 px。S15 原始冰面从 5.33 升到 6.24 px。两种迁移方式均不采用。

下表是固定上一轮 surveyed 几何后的 P95，单位 px，运动斜率一行为 px/千像素。锁读出组保留各镜原有读出时间。

| 检查项 | surveyed | 纹理与材料联合 | 联合但锁读出 |
|---|---:|---:|---:|
| Jin Shuxian S15 原画 B1 | 2.12 | 2.01 | 2.07 |
| S15 原始 F1 外圈 | 6.49 | 6.78 | 6.86 |
| Chen Xi Jin S14 原画 B1 | 5.62 | 5.82 | 6.07 |
| S14 围挡运动斜率 | 0.72 | 1.91 | 1.91 |
| S14 独立 Ad14 右竖边 | 6.71 | 6.27 | 6.36 |
| Jin Shuxian S22 独立 Ad14 右竖边 | 11.79 | 6.05 | 5.97 |
| Inga S09 历史 Ad14 | 13.52 | 13.98 | 13.98 |

### 原片运动和拟合跳动

`house-motion-steps` 用原生曝光步长复查全部镜内间隔。七镜的样条间隔为 5 ms，其他 86 镜为 20 ms，原片曝光步长均为 256 PTS。用相机轨迹和已有局部时间调整初筛 105 处，原画复测覆盖 818 个间隔。87 处有同向位移突增的背景证据，17 处未通过，1 处支撑不足。通过的位移倍数中位数为 2.01。Jurka 18 处、Inga 6 处、Jin Shuxian 17 处、Chen Xi Jin 18 处、Nayeon Ko 8 处、Okada Mei 9 处、Stefania Gladki 11 处。原片没有跳号。没有据此添加或删除帧。

Chen Xi Jin 已经延长过局部运动时间的 18 处中 17 处得到支持，另 70 处有原画突增、局部时间未延长。S18 的 03:05.180 至 03:05.200，原画背景在画面中心的横向位移相对紧邻两步均值为 1.97 倍，缩放量为 1.43 倍，方向一致性未通过。现用相机对该帧对的背景转移误差中位数为 0.68 px，保留原处理。S13 的 01:58.360 附近还存在先近似静止、再大步移动的组合。两种情况应分开处理。

仅增加 1 ms 的行读出时间，固定场地点的中点弯曲变化 P95 在普通间隔为 0.0038 px，在有位移突增证据的间隔为 0.315 px。S15 在 02:04.680 处，原画的相邻三步横向位移为 25.79、52.48、27.30 px。放开读出时，S15 相对工作版的最大步长与中点弯曲变化分别为 6.61 和 2.15 px，锁定读出重算为 0.46 和 0.014 px。该处早于 B1 复测窗口。联合解的读出时间在 Jin Shuxian S06、Nayeon Ko S04 分别触及 0、19 ms 的试验边界。

### Chen Xi Jin S14 已复现的错误跳动

**02:31.380 至 02:31.400，PTS 1937664 至 1937920。** 原片前后横向位移为 23.22、21.16、21.32 px。工作相机在中间一步给出的横摇约合 40 px。`house-motion-repair` 从八个活动镜头的未证实突增中自动定位这一对。从现用工作版出发，只允许 02:31.120 至 02:31.660 范围内的完整样条支撑变化。保留原有相机机位、畸变、曝光、读出时间和几何。

- 跳点 137 个匹配的转移误差中位数从 20.24 降到 0.72 px。跨越跳点重新匹配的 23 组、1,727 条较长跨度读数，按每组中位数再取中位数，从 17.14 降到 1.62 px。窗口内帧间偏离线性插值的最大采样值从 1.99 降到 0.71 px。
- 整镜 1,488 个曝光、1,487 个中点和 386,016 行原始材料均回放。98 帧窗口里，广告 P95 从 10.79 降到 10.25，冰面从 8.18 降到 8.15，围挡从 5.57 升到 5.58，F1 外圈保持 8.75 px。Ad14 这块广告本身在修复窗口外，整镜 10,281 行的 P95 保持 7.23 px。
- 最接近跳点的 14 帧，广告从 15.51 降到 9.41，F2 外圈从 5.11 降到 2.83，围挡从 4.69 升到 5.16，全部冰面从 5.62 升到 5.69 px。窄范围减少了两秒整体变化，中心区仍有退化。候选单独保存。

**下一步。** 先分离 S14 跳点附近的围挡高度残差与水平运动，再解决 S15 冰线和围挡分属不同位置时的相对偏差。对原片支持的位移突增，单独核查行曝光投影对局部时间的敏感性。暂不批量拉长时间，也不改共同几何。

[原画相邻位移](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_sweep/motion_pixels.jpg>) · [S14 修复对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_sweep/s14_motion.jpg>) · [S14 材料](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_sweep/steps/repair/chen_xi_jin_sp_s14_1937664/materials.csv>) · [候选相机](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_sweep/steps/repair/chen_xi_jin_sp_s14_1937664/solution/repair/chen_xi_jin_sp_s14.npz>) · [全部位移事件](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_sweep/steps/steps.csv>) · [固定列](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_sweep/fixed.csv>) · [投影对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_sweep/contrast.csv>) · [七套节目统计](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_sweep/metrics.csv>) · [验收清单](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/panel_sweep/summary.json>)。


## 原片运动突变与四镜连续相机重算（12 月 15 日）

**保持 `lane4_side_1118` 和七套节目的登记相机。** 局部时间修复已有可重复读取的筛选版。四组共同参数都保留为候选。[入口与各列定义](../../docs/PTZ_EXPERIMENT.md#原片位移与连续相机局部时间--house-exposure-clock) · [试验设置](ptz_exposure_clock.json)

### 原画与时间

独立扫描 93 镜、59,727 次原片展示和 59,634 个镜内间隔。合并原画提名、旧跳点与切镜检查，共查 111 处，88 处有全分辨率背景突增证据。其中 17 处已有局部时间补偿，71 处新增试算，包含 Jurka S04 在 01:08.000 处的突增。Chen Xi Jin S18 原来伸长的另一处时间保留。Chen Xi Jin S13 的 PTS 1515008 与 1515264 画面近乎相同，试算共用姿态。原片 PTS、时基和展示次数不变。

在 71 处新增突增上逐处取原画匹配误差中位数，再统计这些中位数的 P95。工作版为 2.245 px，只改时钟增至 4.123 px，带入原画背景运动和绝对位置重拟合后降至 1.085 px。同期相邻三步最大帧间弯曲量的 P95 从 6.257 降到 1.482 px。固定控制点增加 1 ms 读出引起的局部中点弯曲变化 P95 从 0.384 降到 0.030 px。

69 个镜头做了局部重算，筛选版采用其中 60 个，另 9 个回退到工作版。24 个镜头沿用原参数。88 处原画突增中采用了 77 处修复。按全部 88 处计算，转移误差中位数的 P95 从 1.912 降至 1.252 px，局部弯曲 P95 从 8.641 降至 3.949 px。只看 71 处新增突增，筛选版对应为 1.455 和 4.010 px。全片最大帧间偏离从 64.66 降到 21.49 px。

本轮筛查容差为局部材料 P95 增量 0.25 px、运动误差增量 0.10 px，调整窗口的帧间弯曲不能增加。九个回退镜头分别为 Chen Xi Jin S14、Jurka S02 与 S10、Okada Mei S05 与 S07、Jin Shuxian S04、S06、S14 与 S17。S15、S22 与 Inga S09 进入筛选版的仅为局部时间和轨迹修复。下表中的共同参数和全镜相机改动单独保存在对照组。

对原来已补偿的 18 处，保留其时长后重算内部样条，18 处局部最大弯曲均下降。Chen Xi Jin S09 在 01:16.400、01:16.760 两处从 50.91 和 55.50 降至 1.09 和 0.36 px，S18 在 03:05.180 从 22.89 降至 0.67 px。切镜前另有两处按原时长处理，Jin Shuxian S19 在 02:23.580 从 8.85 降至 0.27 px，Chen Xi Jin S20 在 03:18.100 从 64.66 降至 0.31 px。

S20 最后一步的全画面 59 个匹配分布在五个分区，转移误差中位数从 26.60 降到 4.21 px。只固定曝光中心再拟合，局部广告 P95 会从 6.20 增至 9.99 px。按广告竖边所在的实际传感器行重新约束并按覆盖缩放后为 6.21 px。另对该步原画上部的广告区域直接做前后向匹配，x 从 640 至 1240、y 从 20 至 370 的 103 个内点误差中位数从 1.23 降至 1.02 px，缩窄至 x 从 620 至 970 的 106 个内点从 1.31 降至 1.02 px。该区域随时间可能被手臂遮挡，以上两项只用于最后一步。03:17.100 处整幅画面仅 18 个内点、两个分区，保留原时钟和失败标志。

镜头开头单独检查出五处异常。Jin Shuxian S02、S07、S10 的第一步最大偏离分别从 9.18、17.00、20.97 降至 0.07、0.18、0.09 px。Jin Shuxian S14 因围挡 P95 增加 0.34 px 暂缓。Chen Xi Jin S20 开头 03:16.980 的 49 个匹配只覆盖两个分区，未改变起始姿态，仍有 21.49 px 的帧间偏离。这一处是筛选版全场最大值。原片切镜前后的位移测量不跨镜头。

[帧间曲线](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/exposure_clock/timing.png>) · [已有补偿与切镜前原画](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/exposure_clock/exceptions.jpg>) · [切镜后原画](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/exposure_clock/starts.jpg>) · [逐镜最大偏离](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/exposure_clock/interval_bounds.csv>)

### 联合求解

四镜均重解连续 PTZ。共同安装与压条参数在七套节目回放，按工作版原始材料、求解实际材料和独立原画分别核对。共核对 21,313,739 行原始输入、195,185 条原增补记录的覆盖、318,274 个有效 B1 读数、371 对画面的 27,376 条纹理对应。下表列 P95，除倾斜外单位为 px。

| 检查 | 工作版 | 联合 | 锁读出 | 固定安装并加入多帧位移 | 再锁镜头 |
|---|---:|---:|---:|---:|---:|
| Jin Shuxian S15 原画 B1 | 2.335 | 2.028 | 2.089 | 2.168 | 2.133 |
| S15 原始 F1 外圈 | 8.451 | 6.676 | 6.744 | 6.841 | 6.416 |
| Jin Shuxian S22 独立 Ad14 右沿 | 22.699 | 5.288 | 4.881 | 5.664 | 10.800 |
| S22 原画 B1 | 2.509 | 2.774 | 2.759 | 2.729 | 2.840 |
| Chen Xi Jin S14 纹理倾斜，px/千像素 | 0.743 | 1.908 | 1.911 | 1.703 | 0.755 |
| S14 纹理转移 | 3.792 | 5.682 | 5.773 | 3.499 | 3.660 |
| Inga S09 原绑定历史广告 | 12.480 | 13.980 | 13.956 | 14.228 | 13.594 |
| S09 复核后历史广告 | 8.939 | 9.708 | 9.684 | 9.931 | 9.549 |
| S09 新增 759 个白框读数 | 1.615 | 2.804 | 2.819 | 2.293 | 1.384 |

联合解中三镜副机读出从 1.507 变到 10.951 ms，S09 主机从 12.575 变到 8.221 ms。S14 锁读出仍有明显倾斜退化，固定镜头后接近工作版。S22 原 18 个右沿点含 4 个手机图案误读，原绑定 P95 从 51.261 升至 68.737 px，重读后同一组 18 行从 22.332 降至 5.119 px，与独立右沿改善一致。Inga S09 一部分历史点把蓝底外沿当作白框左沿，分开复算后仍有退化。

S14 在 02:31.380 至 02:31.400 的跳动单独用前一阶段的局部候选处理。此处原片间隔保持 20 ms。联合解将 137 个背景匹配的转移误差中位数从 20.24 降至 0.69 px，23 组跨步匹配的中位数从 17.14 降至 1.26 px。中心 14 个曝光的围挡下沿 P95 从 5.28 增至 6.09 px。只用局部解时，下沿实测相对投影的有符号中位数为 −2.40 px，上沿为 −0.04 px。相邻的 F2 中圈与外圈在画面右侧反向偏移。后续优先查该窗口下沿与冰面之间的相对尺度，再处理 S14 的镜头畸变与 S09 新旧印刷边缘冲突。

[相邻原画](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/exposure_clock/checks.jpg>) · [重复展示与新增提名](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/exposure_clock/source.jpg>) · [四镜原画局部对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/exposure_clock/native_checks.png>) · [镜头选择](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/exposure_clock/selection.csv>) · [逐步运动](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/exposure_clock/motion.csv>) · [局部窗口](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/exposure_clock/windows.csv>) · [跨步](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/exposure_clock/cross.csv>) · [材料统计](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/exposure_clock/metrics.csv>) · [逐镜候选](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/exposure_clock/solution>) · [重放清单](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/exposure_clock/summary.json>)

## 2026-12-16　镜头畸变、同列 F2 与历史广告复核

**保留共同场地 `lane4_side_1118` 和现有登记。** 新筛选版只替换 Chen Xi Jin S14、Inga S09 的连续轨迹。副机读出仍为 1.507 ms，S09 主机为 12.575 ms。沿用上轮原片时钟，S14 的 02:31.380 到 02:31.400 仍为 20 ms。新筛选版有 61 镜使用候选，24 镜沿用工作版，另外 8 镜维持原有回退。上轮文件和原始观测不变。

```powershell
.\.venv\Scripts\python.exe -B -u -m rinkspace ptz-experiment --spec events/ankara_2026/ptz_experiment.json --house-fit events/ankara_2026/ptz_house_print.json --out events/ankara_2026/qa/house_print_1214 --stage house-lens-depth --resume --workers 4 --max-new-npz-gib 0.08
```

### Chen Xi Jin S14

在相同连续轨迹、相同 59 对画面和 3,808 个纹理对应上，单独更换 p1，倾斜 P95 从 0.753 上升到 1.729 px／千像素。单独替换读出时间为 0.750。完整替换后为 1.703，单独撤回 p1 回到 0.774。首次消去 PTZ 后，围挡下沿和 F2 同向推动 p1，B1 方向相反。这里的归因针对上轮拟合为何退化。

锁读出重解，放开四个畸变项时倾斜为 1.740，锁 p1 后为 0.755，原画 B1 从工作版 5.986 改善到 5.741 px。再放开高度，机位上升 8.26 mm，同列外圈间距偏差中位数从 4.93 降至 4.20 px，整镜 B1 却升到 6.827 px。这三组均只作对照。

实际提案保留原镜头和机位，在上轮局部轨迹上加入紧支撑的平滑控制修正，保护每类材料的尾部误差。全镜回放后的 02:31.380 窗口如下，单位为原画像素。

| 量 | 上轮筛选版 | 上轮局部候选 | 本次筛选版 |
|---|---:|---:|---:|
| 137 个背景匹配的中位数 | 20.236 | 0.716 | 0.712 |
| 23 组跨越跳点的多步匹配中位数 | 17.143 | 1.620 | 1.237 |
| 14 个曝光的广告 P95 | 15.507 | 9.415 | 9.596 |
| 同窗围挡 P95 | 4.689 | 5.164 | 4.821 |
| 同窗下沿 P95 | 5.275 | 5.755 | 5.370 |
| 同窗冰面 P95 | 5.620 | 5.690 | 5.828 |

局部材料最大增幅 0.208 px，沿用 0.25 px 容差。重新取同一曝光、同一列的踢脚下沿和 F2 边缘，165 个地址中外圈 77 对、中圈 61 对可用，分别覆盖 10 次曝光。实测间距减投影间距的中位数仍为 +4.98、+5.49 px。此处跳动已有改善，持续间距偏差仍在。

### Inga S09

逐条复现 8,440 个有搜索记录的原始印刷点。此前确认的白框左侧 537 个、右侧 52 个读数，当时搜索半径为 5 px。对齐同一原片行，实测边界在原搜索中心右方的中位距离分别是 10.58、10.67 px。只换新旧模板，投影横移中位数为 −0.86、−0.17 px。旧搜索窗口无法覆盖这批真实边界。核查 03:10.760、03:12.420、03:13.240，分别可见二维码内部纹理、蓝底外沿与真实白框。

两个相机对照都提示超出原搜索范围的点有 2,678 个。要求同曝光有原画白框支持、排除已修订和可重复确认的点后，53 次曝光中的 239 个旧自动点降低权重，含字母 160、手机图案 42、二维码 37。其坐标、原始标签和正权重保留。它们是存在搜索局限的读点，未强行重绑。全步与半步均改善现用白框，旧组超限，最终取 1/8 步。

| S09 P95，px | 上轮筛选版 | 降权后全步 | 本次筛选版 |
|---|---:|---:|---:|
| 759 个复读白框点 | 1.615 | 1.403 | 1.443 |
| 866 个参与拟合的当前白框点 | 4.155 | 2.992 | 4.034 |
| 跨帧纹理转移 | 4.224 | 2.715 | 3.981 |
| 旧广告按原始绑定 | 12.480 | 13.621 | 12.630 |
| 旧广告按复核后绑定 | 8.939 | 9.456 | 9.000 |

固定机位和镜头只重解 PTZ 的对照在复读组是 1.278 px，现用白框 3.047 px，历史原绑定 13.513 px。降低旧观测精度对所有材料没有一致收益，未把这一策略推广到其它节目。

### 七套节目复核

逐镜核对 93 镜、59,727 个曝光、59,634 个帧间中点、21,313,739 行原始观测和 195,185 条原增补记录，零留出。核对上轮 2,397 组筛选版统计和上游 2,190 组工作版统计。既有 318,274 个原画 B1 读数的总体 P95 维持在 4.35 px。其余 91 镜使用上轮筛选版。

对 F2 的 529,373 个可滑动原始地址，按同帧围挡分支种子和可测方向取得 291,863 次复读机会，203,350 对同时通过踢脚下沿与冰弧检查，覆盖七套节目 31 镜、6,701 个曝光。原始高残差中的 Nayeon Ko S04 仅 3 对来自 1 个曝光，代表性有限。近弧与远弧再按同帧横向互为最近邻配对。下表限制横向差不超过 1 px，F2 外圈共 8,113 对、3,170 个曝光。先在曝光内、再在镜头内、最后在机位内取中位数。正号表示实测比模型更靠下或间距更大。

| 机位 | 镜头 | 曝光 | 两弧中点相对下沿偏差，px | 近远弧间距偏差，px |
|---|---:|---:|---:|---:|
| 主机 | 12 | 1,865 | +0.10 | −2.64 |
| 副机 | 3 | 641 | +5.68 | −3.23 |
| 端部 | 9 | 664 | +1.42 | +3.38 |

主机 12 镜中有 11 镜弧间距偏差为负，端部 9 镜中 8 镜为正。放宽至 24 px 时分别为 −2.69 和 +4.42 px。中圈在 1 px 条件下分别为 −2.80 和 +3.26 px。只看冰弧、不扣除下沿时外圈方向也一致。副机严格配对中的 624 次曝光来自 Chen Xi Jin S14，Jurka S11 有 15 次，Chen Xi Jin S04 有 2 次。Okada Mei S06 仅在宽配对下有 66 次曝光，中点相对下沿 +9.55 px。

下一步先用同一曝光的邻近直线与独立纵向比例核对副机中点偏差，再区分靶圈印刷宽度、可见色带边界和投影尺度对近远弧间距的影响。保留方向相反的端部镜头、弱证据和无法复读的地址。

[原画与读点](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/lens_depth/native.png>) · [六个镜头对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/lens_depth/arc_samples.jpg>) · [筛选表](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/lens_depth/selection.csv>) · [逐镜统计](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/lens_depth/metrics.csv>) · [逐帧间距](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/lens_depth/section.csv>) · [弧间距与中点](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/lens_depth/arc_pairs.csv>) · [观测覆盖](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/lens_depth/coverage.csv>) · [历史搜索复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/lens_depth/ink.csv>) · [筛选候选](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/lens_depth/solution/proposal>) · [回放清单](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/lens_depth/summary.json>)

## 2026-12-16　F2 同列冰线、红带与机位相对偏差

**保留共同场地 `lane4_side_1118` 和上轮筛选相机。** 相机、围挡和冰线固定，先用其它材料预测 F2 的误差，再用同一套节目检验共同圆心、半径和表观高度。部分副机中点偏差能由邻线解释，仍缺远侧冰线夹住靶圈。各机位对带心间距的要求方向相反。

```powershell
.\.venv\Scripts\python.exe -B -u -m rinkspace ptz-experiment --spec events/ankara_2026/ptz_experiment.json --house-fit events/ankara_2026/ptz_house_print.json --out events/ankara_2026/qa/house_print_1214 --stage house-ring-scale --resume --workers 4 --max-new-npz-gib 0.08
```

### 清理直线参照

按原片时钟在七套 93 镜重放 59,727 次曝光和 59,634 个帧间中点，核对 21,313,739 行原始观测、195,185 条原增补和 11,264 行既有零精度记录，零留出。标线沿用 Stefania 的 20 mm 及其它六套的 0 mm 工作光学深度。新增采样不依赖上轮成对读数，9,269 次曝光产生 51,025 个候选列，23,718 列完整读出四条边，覆盖七套 34 镜 6,840 次曝光。其中 16,399 列也直接量到黄踢脚下沿。

Jurka S11 在 PTS 2366976 的一处球门线暗谷比预测低 10.77 px，与蓝色球门区弧投影仅相隔约 1 px。Inga S06、Nayeon S10 也出现同类误读。复核直线时将整个带宽及实测偏移量计入邻近图案检查，50,781 个初筛读数保留 48,600 个。副机球门线由 140 个剩 9 个，其中 Jurka S11 的 127 个均剔出比例估计。所有原始记录保留。另取半椭圆蓝漆边缘，副机 8,457 次有几何交点的机会中，没有一次同时满足亮度和蓝色度检查。

### 副机同一曝光与同列的中点

正值表示原画比投影靠下或间距更大。中点取四个边界 y 的均值。近远间距取两侧红带中心的距离。每次曝光取中位数，再取镜头中位数。下表只用同列两条不同冰线，两线相隔至少 55 px，沿 y 线性外推最多 1.5 倍线距。副机没有合格的两侧夹持样本。单位为原画像素，比例列除外。

| 镜头 | 曝光 | 邻线比例变化 | 中点原偏差 | 扣除后 | 近远间距原偏差 | 扣除后 |
|---|---:|---:|---:|---:|---:|---:|
| Chen Xi Jin S14 | 152 | −2.57% | +4.21 | +1.62 | −2.98 | −1.82 |
| Okada Mei S06 | 30 | −1.49% | +2.98 | −0.71 | −1.88 | −1.36 |
| Jurka S11 | 121 | −0.89% | −0.03 | −0.28 | −1.29 | −1.09 |

- Chen S14 同时有下沿的 151 次曝光，下沿为 −2.46，中点 +4.20，间距相对下沿多 6.78。lane2 的 F 端横线与 edge2 有 142 次，估计比例变化 −2.60%。只用横线与 B1 的 16 次为 −2.49%。另限四个边界与其它图案相隔 6 px 以上，134 次曝光扣除后的中点和间距分别为 +1.62、−1.78。
- Jurka S11 在这 121 次曝光中下沿为 −4.64，中点相对下沿 +4.63。仅用 B1 和 C 也有 121 次，中点从 −0.02 变成 −0.25。若把与下沿的全部差值用来移动 F2，会损害原来已接近画面的靶圈。Okada S06 的下沿为 −4.04，中点相对下沿 +7.11。各列分开取中位数。
- 陈述范围限于上述复测子集。其它副机双线外推只有 Chen S04 两次、Jin S06 与 S19 各一次。Nayeon S04 有两次四边完整观测，仍不足以代表该镜。相关原读点纳入参数试算。

### 近远弧与色带

逐机位对各镜头等权取中位数，单位 px。变模糊列为把拟合高斯标准差分别固定到 75% 与 125% 后重新拟合，取两者中带心间距改变量绝对值的较大者，再按曝光、镜头、机位汇总。

| 机位 | 镜头 | 曝光 | 外界间距 | 中界间距 | 带心间距 | 平均带宽偏差 | 变模糊 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 主机 | 16 | 3,162 | −2.74 | −2.53 | −2.63 | −0.18 | 0.05 |
| 副机 | 8 | 1,538 | −3.18 | −2.55 | −2.75 | −0.46 | 0.06 |
| 端部 | 10 | 2,140 | +1.73 | +1.06 | +1.33 | +0.43 | 0.08 |

主机及副机各镜头带心间距均为负，端部 8 镜为正。只看投影中央列，主机 15 镜、副机 4 镜全负，端部 10 镜全正。只留四界离其它图案大于 6 px 的列，三机位分别为 −4.25、−3.14、+3.22。只对 ≥20 次曝光的副机四镜取中位数为 −2.73。用梯度峰替代成像拟合，三机位分别为 −2.76、−2.64、+1.17。对称模糊或单纯加宽红带都无法解释这种方向差。这里的带宽指可见轮廓的像素宽度，物理印刷宽度仍与视角和投影比例相关。

### 两侧对照与共同参数

把同一曝光、离投影中心等远的左右两列配成一组。Jurka S10 端部有 108 次曝光，左列的近远带心间距偏差 +4.56 px，右列 −2.27 px。按对取右减左的一半，中位数 −3.52。只改半径时为 −3.50，加入圆心移动为 −2.79，再加入表观高度为 −1.55。左右半和仍从 +1.24 变成 +1.48。Chen S14 副机 213 次曝光，左右分别是 −4.04、−3.98，半差只有 −0.01。三项全开时半和从 −3.97 变成 −3.78。端部存在明显左右不对称，S14 的主要矛盾在两侧共有的间距。

39 镜的 727,721 条 F2 相关记录参与线性化试算。保持相机、相邻冰线和其它场地参数固定，重新投影全部受影响的点和所有复测列，12 组试算均未丢失交点。原有 F2 组的绝对像素 P95 如下。高度列同时求圆心和半径，高度是每套原光学平面上的共同增量。

| 镜头 | 上轮筛选 | 仅半径 | 加圆心 | 再加高度 |
|---|---:|---:|---:|---:|
| Chen Xi Jin S14 | 8.86 | 8.71 | 9.13 | 7.25 |
| Okada Mei S06 | 7.08 | 7.00 | 7.57 | 5.19 |
| Jurka S11 | 2.31 | 2.16 | 2.25 | 3.08 |
| Jurka S10 | 8.04 | 8.35 | 6.20 | 4.60 |
| Inga S03 | 4.84 | 5.09 | 4.76 | 5.86 |
| Inga S06 | 4.10 | 3.64 | 3.67 | 4.32 |
| Nayeon Ko S04 | 29.56 | 29.92 | 29.38 | 31.84 |

- 只改半径时中界 −12.61 mm、外界 −10.32 mm。加入平面圆心位移后为 −8.53、−4.18 mm，圆心移 −28.66、−4.30 mm。再放开表观高度时位移为 −32.93、+23.86、−5.59 mm，中外界半径改 −13.11、−2.49 mm。对应三组全步，原有 F2 组 P95 超过 0.25 px 增幅的镜头分别有 8、9、13 镜。Nayeon S04 原绑定的 693 条 F2 记录与两次四边复测覆盖不同，单列风险。
- 逐组回溯半步、1/4、1/8 步。以每镜 F2、分来源和各圈层、直接复测中点及间距的 P95 分开检查，只有 `radii_8` 和 `plane_8` 三组均未超限。前者让端部 11 镜原有 P95 全升。后者端部 11 镜全降，但副机 12 镜中 9 镜上升，Chen S14 直接复测中点相对下沿从 +7.06 到 +7.12，Okada S06 从 +7.39 到 +7.43。低于容差的改动没有解决重点副机的偏移，保留对照，不修改场地。
- 下轮优先从横向更宽的同机位画面上沿球门区外侧追踪远端冰线，区分踢脚下沿真实接冰位置和半高取边。用新增的远侧实测与近侧横线夹住 F2，配合左右成对读数，分别检验副机景深和端部圆心。复查时保留 Inga S03、S07、Jurka S11 和 Nayeon S04。

[五镜原画与放大图](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_scale/native.jpg>) · [球门区域排查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_scale/goal.jpg>) · [覆盖与失败计数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_scale/coverage.csv>) · [冰线比例](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_scale/scale.csv>) · [下沿对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_scale/wall.csv>) · [红带与成像](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_scale/bands.csv>) · [左右对称列](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_scale/symmetry.csv>) · [原材料回放](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_scale/material.csv>) · [同列回放](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_scale/trial.csv>) · [退步检查](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_scale/regressions.csv>) · [完整清单](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_scale/summary.json>) · [方法说明](../../docs/PTZ_EXPERIMENT.md)
## 2026-12-16 · 远侧冰线、可见接冰边与 F2 双侧检验

继续用 `lane4_side_1118` 和上一轮筛选的连续相机，保留原登记。共同试算中保留 `balanced_2` 供后续比较。它在主机与端部都能小幅减少左右偏差，但副机仍差数个像素，Inga S07 中央开口的原画复测也出现退步。8 镜相机候选单独存放，未叠加场地改动。

```powershell
.\.venv\Scripts\python.exe -B -u -m rinkspace ptz-experiment --spec events/ankara_2026/ptz_experiment.json --house-fit events/ankara_2026/ptz_house_print.json --out events/ankara_2026/qa/house_print_1214 --stage house-ice-contact --resume --workers 4 --max-new-npz-gib 0.08
```

### 原片和材料身份

按原片整数 PTS 和各自原生时基重放七套 93 镜、59,727 个曝光、59,634 个中点。21,313,739 条原记录、195,185 条原增补，既有 11,264 条零精度记录单列，未新增留出。完整复测 F2 四边的有 34 镜、6,840 次曝光、23,718 列。以下误差为实测减投影，正值向下。各列先在曝光内取中位数，再按镜头取中位数，汇总时每镜等权。间距指近远两条红带的带心间距。左右半差等于右列间距误差减左列间距误差后除以二。

- 球门区域复查 42 镜的 77,235 个位置。465 个暗带候选通过蓝漆、竞争材料、两侧独立取峰及邻帧复现检查，覆盖 254 次曝光。211 个来自额外横向采样，254 个在原靶圈列，231 个同列可读全 F2 四边。保留单帧亮度和失败掩码。跨曝光只检查复现，未传播坐标。
- 同曝光同列、远近两线分别在外圈两侧的有 28 组，Chen S14 占 27 组、14 次曝光，Okada S06 占 1 组、1 次曝光。前者远侧候选 +18.43 px，近线 −0.96 px，两线给出的比例变化 −4.94%，间距残差 −2.88 → −0.93 px。但中点实测 +6.88 px，两线预测 +14.84 px。逐次相减后中位数为 −7.70 px。远侧暗带身份与局部线性尺度仍有冲突。只在对照试算中给予弱权重，未改绑原球门线。
- 作为近侧参照的 lane2:edge2 在 Okada 的 147 列中有 144 列最近的竞争线为 A4，Chen 的 76 列中有 63 列。两镜最近材料距离中位数只有 3.74、4.71 px。Jurka S11 没有通过的远侧候选。未用蓝漆弧、推算出的远线或其它曝光补数。

### 踢脚板下沿

25,365 个旧半高边中，16,122 个同时具备亮度与局部色度证据，10,435 个可同列复测靶圈。下表只取后者，单位 px。新交界取亮度转折与扣除局部冰面黄度后的半高位置的平均。表内各列独立汇总。

| 镜头 | 曝光 | 亮度相对旧边 | 局部色度相对旧边 | 新交界相对旧边 | F2 中点相对旧边 | 相对新交界 |
|---|---:|---:|---:|---:|---:|---:|
| Chen Xi Jin S14 | 1,089 | −0.94 | −0.52 | −0.74 | +7.07 | +7.77 |
| Okada S06 | 142 | −1.16 | −0.52 | −0.89 | +8.29 | +9.15 |
| Jurka S11 | 174 | −1.78 | −0.35 | −1.05 | +5.24 | +6.28 |

交界均比旧取边高，不能解释原有偏差。在同时量得蓝条上沿的样本中，Jurka S11 蓝条 −4.94 px、交界 −6.10 px，整段围挡同时偏高。Chen S14 对应 +0.24、−3.87 px，Okada S06 对应 −0.52、−5.12 px。三镜不宜套统一板高修正。被积冰或反光遮住的实体底边仍缺独立可见标志，物理冰面高度不动。

### 副机景深与端部左右差

- 固定相机，用副机逐镜中点推算共同表观高度增量 −13.72 mm。副机 8 镜中点绝对误差中位数降低，但把原本接近的 Jurka S11 中点从 −0.40 推到 −3.63 px，Chen S14 近侧线中位数由 −1.42 到 −8.59 px。全场标线试算有 91 镜至少一组材料 P95 增幅超过 0.25 px，缩到八分之一仍有 87 镜。保留各节目原有标线光学深度。
- 原画左右配对的端部 10 镜、主机 15 镜半差中位数均为负。端部单独反推平面圆心改动 x −43.01、y +51.01 mm，半步让端部半差绝对值中位数从 2.27 降至 1.17 px，主机从 1.25 增至 1.52 px。三机位只限制误差增长的 `guarded_4` 通过数值容差，但 15 镜主机左右半差绝对值全部增大。
- `balanced` 约束主机和端部逐镜左右差、副机中点和间距，兼顾其它机位的中点与间距。全步有 Inga S03 和 S07 两镜原材料超限。半步 `balanced_2` 的圆心、表观高度增量分别为 −2.515、+0.448、−0.265 mm，中外半径同减 1.068 mm。39 镜有对应原始或增补材料，所有同列交点均能复现，最坏原材料 P95 增幅 0.244 px，最坏复测增幅 0.129 px。
- 半步的副机中点绝对误差中位数 3.685 → 3.628 px，间距 2.751 → 2.721 px。副机中点改善 7/8 镜，圈距改善 8/8 镜。主机左右半差绝对值 1.248 → 1.235 px，15/15 镜改善。端部 2.265 → 2.207 px，10/10 镜改善。Jurka S10 半差仍有 −3.42 px。Jurka S11 中点 −0.40 → −0.44 px，Inga S03 中点 −0.39 → −0.51 px。Nayeon S04 四边可用曝光只有两次。
- 单独复核 Inga S07 的 F2 中央开口。历史批次仅一条该边界观测，PTS 1961472，像素 (1131.20, 965.32)。沿该材料点前后各 12 次曝光跟踪原片，横向 17 px 沿切向取样，纵向 ±15 px，在中心 ±8 px 内测转暗梯度峰。该次复测的原投影偏差 −0.07 px。PTS 1958400–1964544 的 25 次复读绝对偏差中位数现用 0.37、半步 0.55、全步 0.80 px。保留其原身份和权重。该项另附原片抽查，不参与求解。
- 固定场地，另对有四边复测的副机 8 镜和端部 10 镜重算支点与连续 PTZ。全步 8 镜材料超限。缩步后有 8 镜同时改善各自目标并通过筛查。Jurka S10 半步的左右半差 −3.525 → −3.501 px，Jin Shuxian S03 的中点 +7.48 → +7.27 px。其余镜头按筛选表回退。相机收益偏小，只保留显式候选。

### 七套节目对照

`balanced_2` 与现用相机配合的几何试算。下表统计各节目能完整复测四边的镜头，误差为每镜中位绝对值再取节目中位数，单位 px。全部 93 镜均参加原观测与时钟核对。

| 节目 | 总镜数 | 四边复测镜数 | 四边曝光 | 中点原值 → 半步 | 间距原值 → 半步 |
|---|---:|---:|---:|---:|---:|
| Stefania Gladki | 9 | 3 | 1,127 | 0.511 → 0.501 | 2.468 → 2.450 |
| Inga Gurgenidze | 10 | 3 | 1,204 | 0.720 → 0.694 | 1.615 → 1.584 |
| Jessica Jurka | 12 | 7 | 997 | 0.614 → 0.612 | 2.533 → 2.491 |
| Okada Mei | 9 | 4 | 456 | 0.755 → 0.688 | 2.634 → 2.600 |
| Jin Shuxian | 24 | 6 | 220 | 2.511 → 2.463 | 2.699 → 2.666 |
| Chen Xi Jin | 20 | 6 | 1,557 | 1.808 → 1.788 | 2.622 → 2.590 |
| Nayeon Ko | 9 | 5 | 1,279 | 1.770 → 1.749 | 2.880 → 2.826 |

下一步应在 lane2:edge2 与 A4 的交叉区域分别沿直线和弧线追踪可分离段，先解决近线身份，再独立测量靶圈位于画面两边时的横向端点。保留 Jurka S11 和 Inga S07 作为高风险对照。

[原片和局部增强](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ice_contact/native.jpg>) · [远线地址](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ice_contact/far.csv>) · [近线竞争材料](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ice_contact/rivals.csv>) · [交界与线距](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ice_contact/control.csv>) · [七套试算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ice_contact/trial.csv>) · [跨镜退步](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ice_contact/decisions.csv>) · [相机筛选](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ice_contact/selection.csv>) · [Inga S07 原画](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ice_contact/centre_check.png>) · [25 次原片复读](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ice_contact/centre_check.csv>) · [证据及参数](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ice_contact/summary.json>) · [方法说明](../../docs/PTZ_EXPERIMENT.md)

## lane2 与 A4 分支、F2 横向端点复核（2026-12-16）

**沿用 1118 场地和现有节目登记。** 新增了从原片分辨交叉分支和测量 F2 外沿的流程。旧半步被独立端点否决。下述 `direction` 是目前共同方向中值得保留的对照，双端中心改善量的逐镜中位数只有 0.041 px。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment --spec events/ankara_2026/ptz_experiment.json --house-fit events/ankara_2026/ptz_house_print.json --out events/ankara_2026/qa/house_print_1214 --stage house-ring-controls --resume --workers 4 --max-new-npz-gib 0.08
```

复用 `lens_depth` 筛选相机与各节目原标线平面，93 镜、59,727 次原生曝光、59,634 个帧间中点。21,313,739 条原观测和 195,185 条增补全部按既有台账回放。原始权重、人工确认及历史零精度记录不动。映射到原画后，误差按实测减投影，右、下为正。所有 PTS 均指各自节目原片。

### 交叉区与远近夹测

- 两个交点在 42 镜共进入视野 10,708 次。lane2 直线有 3,241 次能从两侧追踪，A4 有 2,640 次，2,131 次两支同时成立。分开后共有 44,856 个直线读数和 40,969 个弧线读数。合并暗带不重复赋予身份。`lane2:F_transverse` 等第三条线同时参与排除。
- 在上轮有远线和四条色带边界的 231 个地址中，本次专查 `lane2:edge2`。40 列通过双侧追踪，另 2 列通过已分离的同侧线段复读，93 列只能内插，83 列证据不足，13 列在区域外。推断不进入拟合。
- Okada S06 原有 1 次曝光，本次 40 次直接夹测，同列远线 +14.72、近线 +2.81、F2 中点 +6.20 px。近远线预测中点 +9.64 px，中点残差中位数 −3.36 px，间距残差从 −4.24 到 −1.65 px。只取两支都成功的 25 次曝光，中点残差 −3.32 px。
- Chen Xi Jin S14 的 PTS 1929728、1931008 同列近线分别 −1.76、−3.19 px，远线 +15.65、+16.90 px。目标列左右的同一分离段都有读数，附近另有 7、8 次曝光支持。按两线修正后间距剩 +0.13、−0.06 px，中点仍剩 −5.69、−5.96 px。另有 10 次曝光只支持两臂内插，不并入直接统计。两次直接夹测不足以代表整镜。

### F2 外圈的实际横向位置

- 从 12,840 个候选窗口中得到 4,116 个独立单端读数，覆盖 33 镜、3,845 次曝光。双端必须是同一 PTS，符合的有 16 镜、271 次曝光。横向上升沿和纵向弦长外推的差的绝对值中位数 1.97 px，P95 为 6.20 px。在缓存内平移窗口原点重新定位，4,087 个两方向均可复读，最大变化的中位数 0.23 px、P95 为 0.76 px，29 个缺少至少一次复读。
- 主机 8 镜 198 次双端，端机 5 镜 57 次，副机 3 镜 16 次。先逐镜取双端中心偏差中位数，再按机位取中位数，分别是 −12.23、−15.16、+7.13 px。改用弦长外推得到 −14.81、−13.57、+8.49 px，16 镜的两种中心估计方向一致。副机样本集中于 Okada、Chen，不能据此给整台相机加固定平移。
- 12 镜共 109 次曝光可与左右列间距半差反推值同帧对照。Inga S06 的 16 次曝光直接中心 −13.08 px，反推 −12.95 px。Jurka S10 的 4 次直接中心 −18.79 px，反推 −27.18 px。其 16 次双端实测中心中位数 −18.55 px，原画可见直径比投影大 10.40 px。Jurka S11 和 Inga S07 分别有 66、28 个单端通过，均没有同帧双端。
- Chen S14 左端在 PTS 1638912–1640192 的 4 次双端曝光中偏右 7.51 px。其余通过检查的左端读数中，PTS 1640704–1926400 有 166 次，偏右 25.12 px，PTS 1992704–1996544 有 16 次，偏右 15.13 px。三组投影直径中位数约 1,443、1,642、1,169 px，左端所在横坐标也不同。分段原片复核见下方。仅用这三组无法分出变焦、像面位置和时间的贡献。

### 七套节目同源复算

表中为逐镜绝对误差中位数再取节目中位数，单位 px。原值 → `direction`。双端指同次曝光，四边指在一列中读到中外圈的近、远边。两项分别使用本项全部有效读数。

| 节目 | 总镜数 | 两支同时追踪次数 | 单端读数 | 双端曝光 | 水平中心 | 水平直径 | 四边中点 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stefania Gladki | 9 | 71 | 445 | 23 | 8.403 → 8.308 | 3.078 → 3.016 | 0.511 → 0.497 |
| Inga Gurgenidze | 10 | 454 | 1,151 | 80 | 13.825 → 13.786 | 5.809 → 5.731 | 0.720 → 0.681 |
| Jessica Jurka | 12 | 354 | 562 | 23 | 16.858 → 16.618 | 6.424 → 6.408 | 0.614 → 0.606 |
| Okada Mei | 9 | 226 | 399 | 69 | 13.409 → 13.369 | 10.451 → 10.374 | 0.755 → 0.727 |
| Jin Shuxian | 24 | 84 | 208 | 24 | 11.700 → 11.591 | 3.863 → 3.817 | 2.511 → 2.477 |
| Chen Xi Jin | 20 | 73 | 576 | 20 | 7.131 → 7.091 | 6.708 → 6.657 | 1.808 → 1.776 |
| Nayeon Ko | 9 | 869 | 775 | 32 | 14.325 → 14.221 | 4.280 → 4.239 | 1.770 → 1.737 |

- 有 F2 相关原材料的 39 镜逐镜检查。只按双端中心求出的平面位移约为 x −99.93、y +26.36 mm，会丢失 571 个复测地址，36 镜原材料 P95 超限。上轮 `balanced_2` 使 8 镜端点复测 P95 增幅超过 0.25 px，最坏增加 0.704 px。`coupled_2` 通过上限，但主机 16 镜和副机 8 镜的四边间距绝对偏差全部增加。
- `direction` 试移 F2 圆心 x −1.000、y +0.423、表观 z −0.202 mm，中外半径同减 0.052 mm。原材料、复测、端点 P95 最大增幅分别为 0.133、0.077、0.050 px。双端中心 16/16 镜改善，直径 15/16，Nayeon S03 直径增大不足 0.001 px。四边中点 29/34 镜改善，间距 25/34。Jurka S10 中心 −18.55 → −18.27 px。Jurka S11 四边中点 −0.398 → −0.435 px。
- 回到 Inga S07 的 25 次中央开口原片复读，按原列和同一弧重新求交。绝对误差中位数原值 0.366、上轮半步 0.554、`direction` 0.442、`direction_2` 0.389 px。单独改相机的候选为 0.393 px。此项沿用上轮独立抽查，仅作额外核对。
- 固定场地，加入已分离的分支读数和横向实测，在 35 镜重算支点和连续 PTZ，8 镜通过本轮相机候选筛选。Jurka S10、S11，Okada S06 与 Chen S14 均回退。相机与场地试算独立保存，不组合登记。
- 下次先在相同变焦范围、不同画面位置，以及相近画面位置、不同变焦范围，分别比较 F2 同一端、附近冰线和广告。优先补副机双端同时可见的样本，避免只用画面中央的少数双端曝光代表整个镜头。

[交叉原画与标识](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_controls/cross.jpg>) · [横向端点原画](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_controls/tip.jpg>) · [Chen S14 左端分段复核](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_controls/left_check.jpg>) · [近远线同列地址](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_controls/brackets.csv>) · [全量端点与失败原因](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_controls/endpoints.csv>) · [逐镜证据](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_controls/response.csv>) · [几何筛选](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_controls/decisions.csv>) · [原材料和分支复算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_controls/trial.csv>) · [相机候选](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_controls/selection.csv>) · [证据摘要](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_controls/summary.json>) · [方法和字段](../../docs/PTZ_EXPERIMENT.md)


## 全场回放补副机与 F2 横向偏差分离（2026-12-16）

**保留 lane4_side_1118、现有登记及 lens_depth 工作相机。** 副机画面里 F2 的实际中心在网格右侧，主机、端机反向。这里按实测减投影记号，正值表示原画印刷在网格右边。左右端同向偏离，应先排查整圈与围挡之间的相对位置。当前没有可安全推广的焦距或横坐标修正。

```powershell
.\.venv\Scripts\python.exe -B -u -m rinkspace ptz-experiment --spec events/ankara_2026/ptz_experiment.json --house-fit events/ankara_2026/ptz_house_print.json --out events/ankara_2026/qa/house_print_1214 --stage house-ring-transfer --resume --workers 4 --max-new-npz-gib 0.08
```

### 原片与可复核样本

全场原片时基 1/15360，节目原片时基 1/12800。代理片扫 58,680 个时点，36,908 个候选时点有模板分数。排除七套节目覆盖区间和既有回放取样后，人工查看候选原画，按广告和背景立柱确定 51 个互斥取样窗口与遮挡范围。最初仅凭广告外观挑出的 22 段中，19 段背景立柱落在主机一侧。改用 9 张已知主机和 7 张已知副机画面复核，广告间距归一化后，立柱横坐标分别为 419–439 和 447–477。取点准入额外检查亮暗方向，不能确认时不计入。

- 51 个窗口共计划 3,446 次原生曝光。两处追踪失败，锚点为 184012800、255784960。其余 3,383 次有定位检查，31 个窗口通过机位核验，12 个窗口从 10 段画面取得 226 次曝光的 247 个端点，左 124、右 123。双端 21 次集中在两段，分别为 12 次和 9 次。全场 PTS 178868736 初读右端 +45.99 px，扩大人物遮挡后局部广告支撑不足，保留在遮挡复核表，排除出比较。
- 新读 247 个端点的横向偏差全为正，中位数 +11.56 px，独立竖弦读法 +14.50 px。加回未通过相邻曝光确认的 38 条孤立读数，285 条中 275 条仍向右。广告横向残差中位数 −0.05 px，定位使用过这些广告。附近 50 条直线仅核查竖向，lane1:edge0 的 27 条中位 +3.03 px，lane2:edge2 的 11 条 +0.08 px，B1 的 10 条 +3.06 px，其余 2 条为 lane2 横线。
- 此前七套节目有 503 个副机端点，仅出自 Chen Xi Jin、Okada、Jin Shuxian 和 Jurka 的 7 镜。能用两套统一副机参数仅靠广告重定位的有 122 个，分布于 Okada S06、Chen S04 与 S14、Jin Shuxian S03。余下观测仍参与原相机验证。七套节目合计 4,116 个直接端点、271 次双端，逐项复核原 PTS 与身份。

| 来源 | 同曝光双端 | 中心向右 | 中心中位数 px | 竖弦中心 px | 直径差 px |
|---|---:|---:|---:|---:|---:|
| 全场新增副机 | 21 | 21 | +11.41 | +14.78 | −4.13 |
| 七套节目副机 | 16 | 16 | +10.11 | +14.59 | −9.97 |
| 七套节目主机 | 198 | 0 | −13.34 | −15.52 | −5.79 |
| 七套节目端机 | 57 | 0 | −15.74 | −14.20 | +4.23 |

回放只换读出时间时，双端中心中位数由 +11.41 降到 +10.38 px。换整套备选机位参数后为 +9.63 px。中心同向偏差保留，时间参数能影响部分运动镜头。

### 同端匹配

用统一参考副机比较 247 + 122 个端点。表内均为跨段比较。先在同一对镜头内取中位数，再跨镜头对取中位数。增加速度条件后，同段内没有满足全部条件的配对。片段和机位支撑不能完全分离，配对结果只描述所选范围。

| 比较条件 | 曝光对 | 段对 | 主读法差 px | 竖弦差 px | 换机位参数后 px |
|---|---:|---:|---:|---:|---:|
| 焦距差 ≤3%，向右跨 ≥300 px | 28 | 6 | +3.37 | +4.84 | +3.18 |
| 再限制横移与变焦速度 | 8 | 4 | +1.73 | +9.06 | +0.20 |
| 横坐标差 ≤90 px，焦距加长 ≥15% | 32 | 12 | +0.51 | −1.69 | −0.08 |
| 再限制横移与变焦速度 | 5 | 4 | −6.84 | −7.63 | −7.55 |

所有匹配要求纵坐标差 ≤65 px。速度限制为切点水平速度差 ≤250 px/s、对数焦距速度差 ≤0.1/s。控制速度后，横移的估计对读法和机位设置敏感。加长焦距时 4 个段对中 3 个偏差减少、1 个增加。分段分端消除固定差并控制运动后，每右移 500 px 的原像素偏差估计 +0.50 px，每加长 20% 焦距估计 −0.72 px，逐段去除后的焦距估计范围为 −1.52 至 +0.37 px。另按固定焦距折算时，恒定的像素偏差本身也会随焦距加长而缩小。

四组原画对照记录在 `matched_review.jpg`。每格上方为原始亮度，下方同位置提高对比度。橙色为统一机位投影，绿线为水平读法，蓝线为竖弦外推。第一行对照 Chen S04 和 Okada S06，横向相隔 1,457 px，主读法只差 0.63 px。第三行全场 PTS 164082176 与 25314560 的左端横坐标均约 114 px，焦距 11,665 → 13,688 px，偏差 +18.45 → +9.48 px。第四行全场 PTS 97559040 和 Chen S14 节目 PTS 1640704 的偏差随焦距加长由 +13.80 增到 +16.93 px。

### 全量相机检验

七套节目 93 镜、59,727 次曝光、59,634 个中点，零留出。复算 21,527,434 条材料，保留旧零精度台账。27 镜副机全部试用共同增量并重算连续 PTZ 补偿。另 66 镜以原参数重放。

| 副机试验 | 回放每窗端点绝对误差中位数的变化，跨窗中位数 px | 原材料 P95 增幅超 0.25 px 的镜数 | 直接复测超限镜数 | 改善端点的节目镜数 |
|---|---:|---:|---:|---:|
| 入瞳变焦项 | −0.00003 | 0 | 0 | 5/7 |
| 径向与切向畸变 | +0.00175 | 0 | 0 | 5/7 |
| 入瞳与畸变联合 | +0.00167 | 0 | 0 | 4/7 |
| 联合方向放大 | +0.03373 | 9 | 1 | 4/7 |
| 支点 x −18.21、y −56.94 mm | −4.087 | 27 | 11 | 4/7 |
| 支点 1/16 步 | −0.257 | 14 | 1 | 7/7 |
| 支点 1/256 步 | −0.016 | 0 | 0 | 6/7 |

每项都重新求切点和固定列交点，未丢失复测地址。支点全步使 Jin Shuxian S19 围挡上沿 P95 增加 50.72 px，另有 7 镜运动超限。1/16 步最大材料增幅仍为 1.656 px。1/256 步通过数值上限，Jurka S11 端点绝对误差中位数增加 0.003 px，Okada S06 直径绝对误差中位数增加 0.001 px。改善幅度和跨镜一致性都不足以升级。Inga、Nayeon、Stefania 的副机缺少直接 F2 端点，仍按原材料、可用复测和时序检验。

下一步优先在同次曝光上联合检查 F2 两侧邻近冰面材料与广告之间的相对位置。先用不同深度的独立材料核对副机的横向视差，再检验 F2 自身的圆心、直径与取边偏差。保留三机位中心符号和双端直径方向作为约束。

[对照原画](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_transfer/matched_review.jpg>) · [回放端点](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_transfer/native.jpg>) · [双端中心与直径](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_transfer/pairs.csv>) · [逐次匹配](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_transfer/matches.csv>) · [分组对照](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_transfer/contrasts.csv>) · [分段估计](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_transfer/slopes.csv>) · [遮挡复核前](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_transfer/masks.csv>) · [端点及失败原因](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_transfer/attempts.csv>) · [相机试算](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_transfer/decisions.csv>) · [逐镜验证](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_transfer/trial.csv>) · [证据摘要](<D:/CodexData/RinkSpace_Data/events/ankara_2026/qa/house_print_1214/opening_joint/separation/ring_transfer/summary.json>) · [实现与复现](../../docs/PTZ_EXPERIMENT.md)
