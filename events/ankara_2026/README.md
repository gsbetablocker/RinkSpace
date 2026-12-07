# 安卡拉 2026：赛事入口

本赛事以四套短节目联合建场，并在同一冻结冰场上拟合 [Stefania GLADKI 短节目](programmes/stefania_gladki_sp/README.md)的九个镜头。取点定义、场景参数及名义模板见[场景入口](scene/README.md)。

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

本版工程复核覆盖 62 个镜头、33,688 个源曝光。各节目登记记录完整网格回放的覆盖范围。整片视觉验收待完成。[版本说明](scene/s14_boards_1118.md) · [冈田芽衣人体轨迹暂定最终版](programmes/okada_mei_sp/README.md#人体与足鞋结果) · [金书贤 `v4_general_adaptive` 工作版](programmes/jin_shuxian_sp/README.md#人体与鞋刀) · [Chen Xi Jin `v4_general_adaptive` 工作版](programmes/chen_xi_jin_sp/README.md#人体与鞋刀) · [Nayeon Ko `v4_general_adaptive` 工作版](programmes/nayeon_ko_sp/README.md#人体与鞋刀)

### 短节目人体与鞋刀

冈田芽衣短节目人体轨迹暂定最终版为 `a2257c1c`（2026-12-03 指定）。金书贤、高娜妍（Nayeon Ko）和金晨曦（Chen Xi Jin）当前均已完成零硬编码泛用连续人体与整鞋双刃耦合求解，统一升级至共同工作版本 **`v4_general_adaptive`**（2026-12-07 登记，历史 `1130` 固定回放入口 `START_BODY_3D.cmd` 继续保留）。[当前回放与参数登记](body_fit_continuation.json) · [冈田暂定最终版的原片核验](programmes/okada_mei_sp/fit_v11/local_review_a2257c1c.json) · [2026-11-30 四套节目复核记录](body_trajectory_review_1130.md)

| 节目 | 当前指定/工作基线 | 登记入口与 3D 启动器 |
|---|---|---|
| 冈田芽衣 | `a2257c1c`（2026-12-03 暂定最终版） | [登记](programmes/okada_mei_sp/fit_v11/local_review_a2257c1c.json) · [3D 回放](programmes/okada_mei_sp/START_LATEST_3D.cmd) |
| 金书贤 | `f80f94702af4`（`v4_general_adaptive`，2026-12-07） | [登记](programmes/jin_shuxian_sp/body_coupled_v4_1207.json) · [3D 回放](programmes/jin_shuxian_sp/START_LATEST_3D.cmd) |
| Nayeon Ko | `499dd839693b`（`v4_general_adaptive`，2026-12-07） | [登记](programmes/nayeon_ko_sp/body_coupled_v4_1207.json) · [3D 回放](programmes/nayeon_ko_sp/START_LATEST_3D.cmd) |
| Chen Xi Jin | `ce8000595dbf`（`v4_general_adaptive`，2026-12-07） | [登记](programmes/chen_xi_jin_sp/body_coupled_v4_1207.json) · [3D 回放](programmes/chen_xi_jin_sp/START_LATEST_3D.cmd) |

连续人体与随踝运动的刚性 `SkateBinding` 公共状态及回放接口见[公共人体与鞋刀拟合架构](../../docs/REBUILD.md#body-skate-fit)。

## Stefania GLADKI 短节目

2026 年 12 月 1 日指定第 99 轮为 Gladki 短节目的网格与相机参数暂定最终版。节目使用同一冻结几何 `lane4_side_1118`，覆盖 S02–S10，原片 00:32.440–03:25.740，共 8,666 帧。[节目暂定最终版登记](programmes/stefania_gladki_sp/provisional_final_1201.json) · [逐镜头复核与完整回放](programmes/stefania_gladki_sp/review_joint99_1201.md)

## Inga GURGENIDZE 短节目

Inga GURGENIDZE 短节目 S01–S10 使用三套已确认机位和冻结冰场 `lane4_side_1118`。R16 已重载原片 00:30.800–03:24.800 全部 8,701 帧，逐帧表可定位到单节目和全场回放；快摇、局部字形及冰线偏差仍在修正。[节目逐帧检查](programmes/inga_gurgenidze_sp/README.md)

## Jessica JURKA 短节目

已在冻结冰场 `lane4_side_1118` 上登记表演范围和 12 个镜头。单节目 00:34.220–03:27.640 对应全场 02:32:46.150–02:35:39.717，全部 12 镜的机位已由用户确认。[逐镜头时间与机位](programmes/jessica_jurka_sp/README.md)

## 来源与历史

- [赛事清单](manifest.json)、[机位与几何约束](model_constraints/)和[源观测包](observations/source_packets/)记录来源及人工确认范围。
- 前次暂定版见 [2026-11-17](scene/provisional_final_1117.json)与 [2026-11-13](scene/provisional_final_1113.json)。密集观测与稀疏失败对照见 [joint_dense_1118](scene/joint_dense_1118.json)和 [joint_free_1117](scene/joint_free_1117.json)。
- 本赛事结果按[验证说明](../../docs/VALIDATION.md)解释。
