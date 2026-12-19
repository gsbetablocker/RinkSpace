# 公开数据与离线审阅

本页说明仓库内容、原素材来源和复现边界。试用见 [README](../README.md)，能力见 [REBUILD](REBUILD.md)，准确性见 [VALIDATION](VALIDATION.md)。

<a id="public-cleanup"></a>
## 仓库资产与分发范围

公开树包含项目源码、场景定义、已登记的场景和运动控制参数、带来源的数值观测及冻结技术审阅包。当前场地与四节目相机见[安卡拉赛事](../events/ankara_2026/README.md)。人体和鞋刀控制的字段范围见[许可核查](LICENSING_REVIEW.md#body-parameters)。

比赛原片、截图、叠加视频、完整第三方广告图稿、外部模型和已安装的运行环境不随仓库分发。数值记录和冻结包保存用于审阅的原始 UV、整数 PTS、统计 W、人工确认及失败证据。原件与[公开派生身份](../configs/privacy_derivatives.json)各自使用对应字节的 SHA-256。

第三方资产的来源和分发条件见[许可核查](LICENSING_REVIEW.md)。[独立 PTZ 工具](../tools/ptz_verifier/README_zh.md)提供代码和一次抽样的技术报告，复现该报告需要对应源帧或已生成的特征对应。

## 当前模型与数值来源

[赛事指定记录](../events/ankara_2026/scene/current_fit.json)绑定当前共同场地和四套节目。各节目登记记录相机、源时间和回放身份。广告数值源可查 [Ad3](../events/ankara_2026/programmes/okada_mei_sp/ad3_sources/correspondence.json)与 [Ad7](../events/ankara_2026/programmes/okada_mei_sp/ad7_sources/correspondence.json)的对应表，其中保存数值行、源 UV 和 PTS。

## 官方视频与源时间

| 节目 | 官方单节目来源 | 相机处理区间（原片首末帧） |
|---|---|---|
| 冈田芽衣短节目 | [ISU Skating：Mei OKADA](https://www.youtube.com/watch?v=O6j8L8TmfKo) · [源选择记录](../events/ankara_2026/programmes/okada_mei_sp/primary_source_selection.json) | 00:22.120–03:08.680，PTS 283136–2415104，8,329 个曝光 |
| 金书贤短节目 | [ISU Skating：Shuxian JIN](https://www.youtube.com/watch?v=SW1IewLFUyI) · [源选择记录](../events/ankara_2026/programmes/jin_shuxian_sp/primary_source_selection.json) | 00:32.300–03:20.720，PTS 413440–2569216，8,422 个原生帧 |
| Chen Xi Jin 短节目 | [ISU Skating：Chen Xi JIN](https://www.youtube.com/watch?v=f0K6hM9vj7Y) · [节目源与范围](../events/ankara_2026/programmes/chen_xi_jin_sp/rebuild_scope.json) | 00:27.040–03:18.120，PTS 346112–2535936，8,555 个曝光 |
| Nayeon Ko 短节目 | [ISU Skating：Nayeon KO](https://www.youtube.com/watch?v=4orLyh1JO3M) · [节目源与范围](../events/ankara_2026/programmes/nayeon_ko_sp/rebuild_scope.json) | S02–S10，00:20.800–03:08.420，PTS 266240–2411776，8,382 个曝光；不含 S01 |
| Stefania GLADKI 短节目 | [ISU Skating：Stefania GLADKI](https://www.youtube.com/watch?v=aX1WpzuHJ4E) · [节目源与范围](../events/ankara_2026/programmes/stefania_gladki_sp/rebuild_scope.json) | S02–S10，00:32.440–03:25.740，PTS 415232–2633472，8,666 个曝光 |
| Inga GURGENIDZE 短节目 | [ISU Skating：Inga GURGENIDZE](https://www.youtube.com/watch?v=pg4-SZqS0gk) · [相机登记](../events/ankara_2026/programmes/inga_gurgenidze_sp/provisional_final_1218.json) | 00:30.800–03:24.800，PTS 394240–2621440，8,701 个曝光 |
| Jessica JURKA 短节目 | [ISU Skating：Jessica JURKA](https://www.youtube.com/watch?v=zuWPGOOfwMg) · [相机登记](../events/ankara_2026/programmes/jessica_jurka_sp/provisional_final_1218.json) | 00:34.220–03:27.640，PTS 438016–2657792，8,672 个曝光 |

本表记录七套节目的相机覆盖范围。[CPU 报告](REPRODUCE.md)按[五套可复算节目的登记](../events/ankara_2026/README.md#短节目人体与鞋刀)取人体区间。Inga 和 Jessica 的[人体与鞋刀轨迹仍在修订](../events/ankara_2026/README.md#仍在进行的短节目)。

这七个单节目源的时基为 `1/12800`。全场回放的帧对应、源哈希与下载表征由各节目源记录维护。冈田 2026-10-19 冻结失败快照使用历史范围 00:20.020–03:08.680，共 8,434 帧。

## 冻结九镜头失败快照

[节目 review](../events/ankara_2026/programmes/okada_mei_sp/review/README.md)冻结于 2026-10-19，保留九镜头失败状态、模型、配置、材料映射、完整状态、源观测、统计 W、资格召回和必要驱动。该候选未通过完整镜头定位验收，最后工程求解尚未消费原始 W 的统计似然。

归档清单按逻辑路径和 SHA-256 索引 ZIP 成员。模型与关键 JSON 可直接阅读。以下命令检查归档并通过 SHA-256 前缀查询失败候选的模型：

~~~console
python -B scripts/read_offline_review.py --check
python -B scripts/read_offline_review.py --get 42bae4e2a75ab9af
~~~

仅需 Python 标准库，只读取仓库随附的归档。`--check` 核对 ZIP 目录、成员和大小，不重新散列全部内容；`--get` 查询位置与身份。单项提取追加 `--output <新的绝对文件名>`，批量提取使用 `--extract <仓库外的新绝对目录>`；工具拒绝覆盖已有目标或批量展开到项目内，不执行包内代码。

Python 的 `Review.read(原路径或逻辑路径)` 可读取字节。`resource_map.json` 对应旧路径与短文件名；数组 dtype、shape、offset 和行语义按原 packet／manifest 解释。原生文本 checkpoint 即使以 `.json` 结尾，也不能直接当 JSON。

其他有独立输入和状态的历史试验见[节目历史](../events/ankara_2026/programmes/okada_mei_sp/README.md#历史索引)。

<a id="joint6-20261021"></a>
2026-10-21 六镜头候选未通过收敛或验收，详见[状态](../events/ankara_2026/programmes/okada_mei_sp/fit_joint6/status.json)和[范围](../events/ankara_2026/programmes/okada_mei_sp/fit_joint6/scope.json)。

## 复现限制

数值观测、模型身份与资格记录可用于技术审阅；原像素、颜色剖面和完整镜头视觉验收需要对应素材。场地图、分类掩膜与广播画面按各自来源登记。完整拟合、GPU 与人体能力还需[相应环境](../environments/README.md)；`models/rink_vision.pt` 与部分历史人体参数使用 Git LFS。冻结技术审阅 ZIP 使用普通 Git 文件。
