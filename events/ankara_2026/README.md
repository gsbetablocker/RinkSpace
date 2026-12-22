# 安卡拉 2026

**五套短节目可复算，共 42,164 个原生曝光。** 从公开登记的三维轨迹复算速度、动作分段和滑行路径时，只需要 CPU。详见[下载与复算](../../docs/REPRODUCE.md)。坐标、尺度与接冰状态按[验证标准](../../docs/VALIDATION.md)解释。

## 短节目人体与鞋刀

[公开清单](public_results.json)按节目绑定五份文件。版本列指向登记，参数列指向运动 NPZ。表中为人体范围，首末 PTS 均包含在内，原生时基为 1/12800。各行均为已指定的研究结果，空间精度仍在复核。

| 节目 | 命令使用的 ID | 版本 | 参数 SHA-256 前缀 | 首末 PTS | 曝光 | 输入 |
|---|---|---|---|---|---:|---|
| [冈田芽衣](programmes/okada_mei_sp/README.md) | `okada_mei_sp` | [1217b](<programmes/okada_mei_sp/body_provisional_final_1217b.json>) | [25c5cd00ff7c](programmes/okada_mei_sp/body_provisional_final_1217b.npz) | 283136–2415104 | 8,329 | [相机](programmes/okada_mei_sp/s14_boards_1118.json) · [动作](programmes/okada_mei_sp/body_events_v4.json) |
| [金书贤](programmes/jin_shuxian_sp/README.md) | `jin_shuxian_sp` | [1219](<programmes/jin_shuxian_sp/body_provisional_final_1219.json>) | [52fea94d7a4f](programmes/jin_shuxian_sp/body_provisional_final_1219.npz) | 413440–2569216 | 8,422 | [相机](programmes/jin_shuxian_sp/s14_boards_1118.json) · [动作](programmes/jin_shuxian_sp/body_events_1123.json) |
| [Chen Xi Jin](programmes/chen_xi_jin_sp/README.md) | `chen_xi_jin_sp` | [1217b](<programmes/chen_xi_jin_sp/body_provisional_final_1217b.json>) | [ebb16917d38c](programmes/chen_xi_jin_sp/body_provisional_final_1217b.npz) | 346112–2535936 | 8,555 | [相机](programmes/chen_xi_jin_sp/s14_boards_1118.json) · [动作](programmes/chen_xi_jin_sp/body_events_1125.json) |
| [Nayeon Ko](programmes/nayeon_ko_sp/README.md) | `nayeon_ko_sp` | [1217b](<programmes/nayeon_ko_sp/body_provisional_final_1217b.json>) | [75bd2c0d8bdb](programmes/nayeon_ko_sp/body_provisional_final_1217b.npz) | 266240–2411776 | 8,382 | [相机](programmes/nayeon_ko_sp/s14_boards_1118.json) · [动作](programmes/nayeon_ko_sp/body_events_1124.json) |
| [Stefania GLADKI](programmes/stefania_gladki_sp/README.md) | `stefania_gladki_sp` | [1217b](<programmes/stefania_gladki_sp/body_provisional_final_1217b.json>) | [d85468f84b52](programmes/stefania_gladki_sp/body_provisional_final_1217b.npz) | 463872–2633472 | 8,476 | [相机](programmes/stefania_gladki_sp/provisional_final_1201.json) · [动作](programmes/stefania_gladki_sp/body_events_v4.json) |

金书贤的 [1219 版](programmes/jin_shuxian_sp/body_provisional_final_1219.json)修订了 S07 连跳中的 3T 落冰和滑出。[1217b 版登记](programmes/jin_shuxian_sp/body_provisional_final_1217b.json)和[该版参数](programmes/jin_shuxian_sp/body_provisional_final_1217b.npz)保留供历史比较。

### 仍在进行的短节目

[Inga GURGENIDZE](programmes/inga_gurgenidze_sp/README.md) 和 [Jessica JURKA](programmes/jessica_jurka_sp/README.md) 的人体与鞋刀轨迹仍在修订。此前公开的 [Inga 1218 登记](programmes/inga_gurgenidze_sp/body_provisional_final_1218.json) 和 [Jessica 1218 登记](programmes/jessica_jurka_sp/body_provisional_final_1218.json) 保留作历史记录。这两套节目未纳入本次复算清单和曝光统计。

### 本机工作版与 3D 回放

[工作索引](body_fit_continuation.json)绑定本机的参数和回放资产。启动方法见[播放器说明](../../docs/RESULTS_3D_PLAYER_ZH.md)。继续拟合时仍按该索引校验工作版。

本机 3D 启动器　[冈田芽衣](programmes/okada_mei_sp/START_LATEST_3D.cmd) · [金书贤](programmes/jin_shuxian_sp/START_LATEST_3D.cmd) · [Nayeon Ko](programmes/nayeon_ko_sp/START_LATEST_3D.cmd) · [Chen Xi Jin](programmes/chen_xi_jin_sp/START_LATEST_3D.cmd) · [Stefania GLADKI](programmes/stefania_gladki_sp/START_LATEST_3D.cmd) · [Inga GURGENIDZE](programmes/inga_gurgenidze_sp/START_LATEST_3D.cmd) · [Jessica JURKA](programmes/jessica_jurka_sp/START_LATEST_3D.cmd)

连续人体与随踝运动的刚性 `SkateBinding` 公共状态及回放接口见[公共人体与鞋刀拟合架构](../../docs/REBUILD.md#body-skate-fit)。

<a id="暂定最终版本"></a>
<a id="当前四节目完整取点修复"></a>
## 四节目共同几何与完整回放

四套短节目联合建场。共同几何使用 [1118 登记](scene/current_fit.json)，[1210 参考模型](scene/reference_1118_1210.json)用于对照。取点、标线及广告见[场景入口](scene/README.md)。相机与人体可覆盖不同的原片区间，例如 Gladki 的相机有 8,666 个曝光，人体有 8,476 个。

[当前指定记录](scene/current_fit.json)指向冻结的联合登记 `s14_boards_1118`；其共同冰场数值是 `lane4_side_1118`。以下为原片首末帧（含两端），均为 50 fps：

| 冰场与相机登记 | 镜头 | 原片首末帧 | 曝光数 |
|---|---|---|---:|
| [冈田芽衣](programmes/okada_mei_sp/s14_boards_1118.json) | S01–S09 | 00:22.120–03:08.680 | 8,329 |
| [金书贤](programmes/jin_shuxian_sp/s14_boards_1118.json) | S01–S24 | 00:32.300–03:20.720 | 8,422 |
| [Chen Xi Jin](programmes/chen_xi_jin_sp/s14_boards_1118.json) | S01–S20 | 00:27.040–03:18.120 | 8,555 |
| [Nayeon Ko](programmes/nayeon_ko_sp/s14_boards_1118.json) | S02–S10 | 00:20.800–03:08.420 | 8,382 |

本版工程复核覆盖 62 个镜头、33,688 个源曝光。各节目登记记录完整网格回放的覆盖范围。整片视觉验收待完成。[版本说明](scene/s14_boards_1118.md) · [冈田芽衣人体轨迹暂定最终版](programmes/okada_mei_sp/README.md#人体与足鞋结果) · [金晨曦人体轨迹暂定最终版](programmes/chen_xi_jin_sp/README.md#人体与鞋刀) · [金书贤人体轨迹暂定最终版](programmes/jin_shuxian_sp/README.md#人体与鞋刀) · [高娜妍人体轨迹暂定最终版](programmes/nayeon_ko_sp/README.md#人体与鞋刀)

## 另外三套短节目的相机

- [Stefania GLADKI](programmes/stefania_gladki_sp/provisional_final_1201.json) 在冻结场地上拟合 S02–S10 九镜。
- [Inga GURGENIDZE](programmes/inga_gurgenidze_sp/provisional_final_1218.json) 与 [Jessica JURKA](programmes/jessica_jurka_sp/provisional_final_1218.json) 使用各自的 1218 相机登记，重建过程见[方法说明](../../docs/PTZ_RECONSTRUCTION.md)。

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

## 研究记录

- [详细复核日志与历次试算](RESEARCH_LOG.md)保留原始局部读数、分镜差异、失败记录和本机审阅入口。
- [12 月 17 日五套节目原片复查](SOURCE_REVIEW_1217.md) · [前版检查](REVALIDATION_1217.md) · [运动预测实验](MOTION_JEPA_1219.md)
- [原片来源与时钟](../../docs/GITHUB_REVIEW.md) · [人体与鞋刀架构](../../docs/REBUILD.md#body-skate-fit)
