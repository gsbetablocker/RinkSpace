# 安卡拉 2026：赛事入口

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

2026 年 12 月 16 日，五套短节目人体与整鞋双刃连续轨迹统一升级登记为新的**暂定最终版**（[`body_provisional_final_1216.json`](programmes/okada_mei_sp/body_provisional_final_1216.json) 系列），各节目前版暂定最终版（`1215` / `1208` / `1210` / `1212` / `1213`）均作为 `previous_registration` 原件保留：冈田芽衣短节目暂定最终版为 `b30704a0b485`（`v4_local_b10d_p0_fix`，替换 `2026-12-15` 前版 `5d7fa230fbf2`，历史 `1203` 登记 `a2257c1c` 继续保留）；金晨曦（Chen Xi Jin）短节目暂定最终版为 `71c2a05f2cc9`（`v4_local_b8b_p0_fix`，替换 `2026-12-08` 前版 `d4c6969f76eb`）；金书贤短节目暂定最终版为 `32921646c9e7`（`v4_local_b6_working_fix`，替换 `2026-12-10` 前版 `5803eefe10b7`）；高娜妍（Nayeon Ko）短节目暂定最终版为 `9055d47d2b36`（`v4_clean_b31_p0_fix`，替换 `2026-12-12` 前版 `687d2e219847`，历史 `1130` 固定回放入口 `START_BODY_3D.cmd` 继续保留）；Stefania GLADKI 短节目暂定最终版为 `e8d250ea6948`（`v4_local_b18_p0_fix`，替换 `2026-12-13` 前版 `7ace9316c017`）。五套新暂定最终版合计 `84,323` 个原生曝光与帧间中点时刻双靴刚体三维网格互穿全部清零（`0 / 84,323`）。[当前回放与参数登记](body_fit_continuation.json) · [冈田暂定最终版登记](programmes/okada_mei_sp/body_provisional_final_1216.json) · [冈田 1215 前版登记](programmes/okada_mei_sp/body_provisional_final_1215.json) · [冈田 1203 历史登记](programmes/okada_mei_sp/fit_v11/local_review_a2257c1c.json) · [金晨曦暂定最终版登记](programmes/chen_xi_jin_sp/body_provisional_final_1216.json) · [金书贤暂定最终版登记](programmes/jin_shuxian_sp/body_provisional_final_1216.json) · [高娜妍暂定最终版登记](programmes/nayeon_ko_sp/body_provisional_final_1216.json) · [Gladki 暂定最终版登记](programmes/stefania_gladki_sp/body_provisional_final_1216.json) · [2026-11-30 四套节目复核记录](body_trajectory_review_1130.md)

| 节目 | 当前指定/工作基线 | 登记入口与 3D 启动器 |
|---|---|---|
| 冈田芽衣 | `b30704a0b485`（`v4_local_b10d_p0_fix`，2026-12-16 暂定最终版） | [登记](programmes/okada_mei_sp/body_provisional_final_1216.json) · [3D 回放](programmes/okada_mei_sp/START_LATEST_3D.cmd) |
| 金书贤 | `32921646c9e7`（`v4_local_b6_working_fix`，2026-12-16 暂定最终版） | [登记](programmes/jin_shuxian_sp/body_provisional_final_1216.json) · [3D 回放](programmes/jin_shuxian_sp/START_LATEST_3D.cmd) |
| Nayeon Ko | `9055d47d2b36`（`v4_clean_b31_p0_fix`，2026-12-16 暂定最终版） | [登记](programmes/nayeon_ko_sp/body_provisional_final_1216.json) · [3D 回放](programmes/nayeon_ko_sp/START_LATEST_3D.cmd) |
| Chen Xi Jin | `71c2a05f2cc9`（`v4_local_b8b_p0_fix`，2026-12-16 暂定最终版） | [登记](programmes/chen_xi_jin_sp/body_provisional_final_1216.json) · [3D 回放](programmes/chen_xi_jin_sp/START_LATEST_3D.cmd) |
| Stefania GLADKI | `e8d250ea6948`（`v4_local_b18_p0_fix`，2026-12-16 暂定最终版） | [登记](programmes/stefania_gladki_sp/body_provisional_final_1216.json) · [3D 回放](programmes/stefania_gladki_sp/START_LATEST_3D.cmd) |

连续人体与随踝运动的刚性 `SkateBinding` 公共状态及回放接口见[公共人体与鞋刀拟合架构](../../docs/REBUILD.md#body-skate-fit)。

## Stefania GLADKI 短节目

2026 年 12 月 1 日指定第 99 轮为 Gladki 短节目的网格与相机参数暂定最终版（S02–S10，原片 00:32.440–03:25.740，共 8,666 帧）；2026 年 12 月 16 日指定 `e8d250ea6948`（`v4_local_b18_p0_fix`）为本节目人体与整鞋双刃轨迹暂定最终版（替换 2026-12-13 前版 `7ace9316c017`，对齐右下角计时起点 00:36.240–03:25.740，`PTS 463872..2633472`，共 8,476 帧）。节目使用同一冻结几何 `lane4_side_1118`。[网格与相机暂定最终版登记](programmes/stefania_gladki_sp/provisional_final_1201.json) · [逐镜头复核与完整回放](programmes/stefania_gladki_sp/review_joint99_1201.md) · [人体轨迹暂定最终版登记](programmes/stefania_gladki_sp/body_provisional_final_1216.json) · [1213 前版登记](programmes/stefania_gladki_sp/body_provisional_final_1213.json) · [3D 回放](programmes/stefania_gladki_sp/START_LATEST_3D.cmd)

## Inga GURGENIDZE 短节目

Inga GURGENIDZE 短节目 S01–S10 使用用户确认的三套机位和冻结的 1210 参考几何，覆盖原片 00:30.800–03:24.800 的全部 8,701 帧。[节目逐帧检查](programmes/inga_gurgenidze_sp/README.md)

## Jessica JURKA 短节目

已在冻结冰场 `lane4_side_1118` 上登记表演范围和 12 个镜头。单节目 00:34.220–03:27.640 对应全场 02:32:46.150–02:35:39.717，全部 12 镜的机位已由用户确认。[逐镜头时间与机位](programmes/jessica_jurka_sp/README.md)

## 女单自由滑前四名

四套节目已按 1080p50 单节目原片分镜，并逐镜对齐全场回放。下列 61 镜的机位均待用户确认。

| 自由滑名次 | 节目与逐镜检查表 | 镜头数 |
|---:|---|---:|
| 1 | [冈田芽衣](programmes/okada_mei_fs/README.md) | 15 |
| 2 | [金书贤](programmes/jin_shuxian_fs/README.md) | 16 |
| 3 | [Stefania GLADKI](programmes/stefania_gladki_fs/README.md) | 13 |
| 4 | [Elisabeth DIBBERN](programmes/elisabeth_dibbern_fs/README.md) | 17 |

## 来源与历史

- [赛事清单](manifest.json)、[机位与几何约束](model_constraints/)和[源观测包](observations/source_packets/)记录来源及人工确认范围。
- 前次暂定版见 [2026-11-17](scene/provisional_final_1117.json)与 [2026-11-13](scene/provisional_final_1113.json)。密集观测与稀疏失败对照见 [joint_dense_1118](scene/joint_dense_1118.json)和 [joint_free_1117](scene/joint_free_1117.json)。
- 本赛事结果按[验证说明](../../docs/VALIDATION.md)解释。
