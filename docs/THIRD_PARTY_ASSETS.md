# 第三方资产与来源

项目分项许可见 [LICENSE](../LICENSE.md)，公开边界见 [LICENSING_REVIEW](LICENSING_REVIEW.md)。第三方源码、权重、嵌入数据与项目辅助代码分别保留原来源和许可，不能把所有资产认定为随仓库分发或适用同一许可。

## 组件版本与许可来源

下列记录覆盖 RinkSpace 使用的指定版本。历史依赖的版本和摘要可查[资产清单](../environments/third-party-assets.json)，配置和安装入口见[环境说明](../environments/README.md)。

| 资源 | 身份与许可证据 | 边界 |
|---|---|---|
| SAM2／rink_vision.pt | [模型来源记录](../models/rink_vision.provenance.json)、[SAM2 原许可](../models/SAM2_LICENSE.txt) | 固定基础修订、编码器逐字节对应与既有训练事实；派生模型不重标 MIT |
| GVHMR | 上游提交 `6ec3ca39336c50492c0fae65fba2fb831fc7d866`，[固定许可](https://raw.githubusercontent.com/zju3dv/GVHMR/6ec3ca39336c50492c0fae65fba2fb831fc7d866/LICENSE)与[仓库所附许可副本](../environments/third_party_patches/GVHMR_LICENSE.txt) | 自定义教育／研究／非营利及衍生修改非商业条件；项目的三处修改见下文 |
| PyTorch3D | 上游提交 `75ebeeaea0908c5527e7b1e305fbc7681382db47`，观察版本 0.7.8，[固定许可](https://raw.githubusercontent.com/facebookresearch/pytorch3d/75ebeeaea0908c5527e7b1e305fbc7681382db47/LICENSE) | BSD 三条款及 LICENSE-3RD-PARTY；根许可不代替全部嵌入组件核查 |
| FootMR | 提交 `530da95641f906b42ba6792df8e55c1dd667f98d`；[固定来源与文件 SHA](../environments/body-runtime-sources.json)、[固定许可](https://raw.githubusercontent.com/twehrbein/FootMR/530da95641f906b42ba6792df8e55c1dd667f98d/LICENSE) | 外部源码需另行取得，适用研究／非营利及 GVHMR 衍生条件。索引同时记录项目的命名空间适配 |
| CoTracker | 提交 `82e02e8029753ad4ef13cf06be7f4fc5facdda4d`；[固定来源与文件 SHA](../environments/body-runtime-sources.json)、[固定许可](https://raw.githubusercontent.com/facebookresearch/co-tracker/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/LICENSE.md) | 外部源码与权重需另行取得，所选源码许可为 CC BY-NC 4.0 |
| RTMW／RTMLib | [现有权重来源、归档与 ONNX SHA](../environments/body-runtime-sources.json) | 外部推理依赖；源码、模型及环境不随公开树分发，分别适用上游条款 |
| AITViewer／Pyglet | 指定安装版本 1.14.2／2.1.19，分别附 [MIT](../environments/third_party_licenses/AITVIEWER_LICENSE.txt)／[BSD](../environments/third_party_licenses/PYGLET_LICENSE.txt)；[安装身份](../environments/viewer3d-provenance.json) | 外部实现由依赖安装，项目播放器使用 Pyglet 窗口后端 |
| PyQt6／Qt | 安装锁中的 6.12.0 发行物；PyQt6 附 GPLv3，Qt 包元数据标 LGPL v3，证据见[播放器核查](LICENSING_REVIEW.md#viewer3d) | 不随公开树附带运行库。使用 Qt 后端或组合分发须按所用组件核对条款 |
| HMR2／ViTPose／人体工具 | 由 GVHMR 树使用，历史下载链见下文 | 独立上游修订与全部许可尚有缺口，不自动继承 GVHMR 根许可 |
| smplx Python 包 | 历史观察版本 0.1.28，附带自定义许可。参见[官方代码许可](https://github.com/vchoutas/smplx/blob/main/LICENSE) | METADATA 为 UNKNOWN，随包条款含非商业、非转让及禁止分发条件，精确 wheel 身份未确定 |
| Ultralytics | 历史环境分别观察到 8.4.131／8.2.42，[官方仓库](https://github.com/ultralytics/ultralytics) | 相应 METADATA 标 AGPL-3.0；具体使用条件以所选发行版本为准 |

## 项目连接代码与补丁

[body_prior.py](../calibration/program_tracking/body_tracking/body_prior.py)连接 GVHMR／SMPL-X，[observations.py](../calibration/program_tracking/body_tracking/observations.py)连接 ViTPose／YOLO。

[run_vitpose_h.py](../calibration/program_tracking/body_tracking/source_helpers/run_vitpose_h.py)及[来源记录](../calibration/program_tracking/body_tracking/source_helpers/run_vitpose_h.provenance.json)保留 helper 身份，原副本 SHA256 为 `8da96207e0c5a4f20a6d43aacb3f718d3d86c265716ae1fd23b2b166d1a4c172`。helper 与 [calibration companion](../src/rinkspace/calibration_companion/provenance.json)按项目自有辅助代码登记，默认 helper 已直接使用该仓库副本。实际加载的 GVHMR／ViTPose 等依赖仍适用各自条款。

GVHMR 的 `geo_transform.py`、`preproc/__init__.py` 和 `wis3d_utils.py` 修改为延迟导入 KNN、SimpleVO 和 Wis3D。[补丁](../environments/third_party_patches/gvhmr-local.patch) SHA256 为 `0b1ff6e654a618ea85bc9eabe2facccf2dbbfd0d1378bae7c16c570c97e0d2f7`；应用补丁需要匹配的上游修订及文件内容。相关研究为 Zehong Shen 等，*World-Grounded Human Motion Recovery via Gravity-View Coordinates*，SIGGRAPH Asia 2024：[论文](https://arxiv.org/abs/2409.06662)、[官方项目](https://zju3dv.github.io/gvhmr)。

GVHMR 的 DPVO 子模块在历史盘点中为空，[固定安装说明](https://github.com/zju3dv/GVHMR/blob/6ec3ca39336c50492c0fae65fba2fb831fc7d866/docs/INSTALL.md)将其列为可选。RinkSpace 的对应人体路径使用自有相机输入，不据此认定 DPVO 已安装。

<a id="boot-handoff"></a>
### 开放鞋口参考实现的来源

[open_boot_topology.py](../src/rinkspace/viewer3d/open_boot_topology.py) 来自用户提供的 `RinkSpace_Boot_Integration_20261102.zip`，对应成员 `RinkSpace_Boot_Integration_20261102/code/open_boot_topology.py`；交接成员与当前源码 SHA256 均为 `21e1d03bc1b2a189143c832b05003fe3bb00a6c2e3c7677cd66fb831664b4394`。来源 ZIP 的 SHA-256 为 `5d58a894e5ef9cf6d33007ff312a943f17b4ada71760338078ff74f6498d2285`。

它针对项目现有 14 点鞋壳提供开放鞋口连接，交接包未附单独开源许可证、品牌 CAD、人体模型或预训练权重。来源登记不构成独立权利转让，不据研究文献链接认定复制了 FIND／SUPR 实现，也不为该文件推定 MIT 等许可；项目声明仍仅适用于作者实际享有权利的部分。

<a id="skate-handoff"></a>
### 通用下鞋与冰刀参考实现的来源

`skate_template.py`、`skate_contact.py`、`contact_feasibility.py` 及模板测试来自用户提供的 `RinkSpace_Body_Skate_Fix_20261103.zip`，随后接入共同人体状态、原生投影及播放器。包与源成员的 SHA-256 和接入路径见[来源索引](../calibration/program_tracking/body_tracking/skate_handoff.provenance.json)。

该参考模板是通用工程初值，不是品牌扫描、选手鞋的实测模型或已经标定的接冰阈值。交接包未附单独开源许可证；来源登记不额外授予第三方权利，也不为交接实现推定 MIT 等许可。拟合参数与失败状态的公开范围见[参数核查](LICENSING_REVIEW.md#body-parameters)。

ExMR camera-only 比较固定[官方 ExMR](https://github.com/twehrbein/ExMR)提交 `eac72e47339b404c0443f5fb323412e2ce432410`。局部补丁保留[完整上游许可及署名](../environments/third_party_licenses/EXMR_LICENSE.txt)，包括 Leibniz University Hannover 与 GVHMR 原作者通知，衍生修改沿用原教育／研究／非营利和非商业条件。SAM 3D Body／DINOv3 与 HaMeR 分别按各自许可处理；固定资产 revision、SHA 和许可来源见[结果依赖索引](../events/ankara_2026/programmes/okada_mei_sp/spin_models_1104_audit.json)。仓库提供接线、依赖定义和局部补丁。模型和完整上游实现需另行取得。当前 HaMeR 只抽取原网络 token，没有加载或分发 MANO 手模型。

冈田芽依的人体比较及相关候选使用了 Meta 的 SAM 3D Body／DINOv3。研究结果按 SAM License 第 1(b)(ii) 项标明对 SAM Materials 的使用。 [Meta 模型许可](https://huggingface.co/facebook/sam-3d-body-dinov3/blob/main/LICENSE)

<a id="htd-refine"></a>
### HTD-Refine 与 PVA-Net

HTD 审核针对提交 `2fcd6ddef3c4eb75a636062245f80a0136c09b7e`。随该修订保存的 README 将上游代码标为 AGPL-3.0-only，署名为 Dingkun Wei、Zehong Shen、Yan Xia、Georgios Pavlakos、Yujun Shen 和 Xiaowei Zhou。 [固定修订说明](https://github.com/ant-research/HTD-Refine/blob/2fcd6ddef3c4eb75a636062245f80a0136c09b7e/README.md) · [原许可证](https://github.com/ant-research/HTD-Refine/blob/2fcd6ddef3c4eb75a636062245f80a0136c09b7e/LICENSE)

PVA-Net 权重取自上游说明列出的下载目录，权重 SHA 见[节目审核绑定](../events/ankara_2026/programmes/okada_mei_sp/skate_video_1112/audit_followup_1113.json)。该说明把 checkpoint 与代码分开，现有登记尚缺该权重的具体再分发授权。仓库提供上游 PVA-Net 的输入适配和项目数值对照源码。仓库未附上游实现、权重或原始推理材料。分发组合应用时须按实际组合核对 AGPL 与各依赖的适用条款。

## 权重与小型数据

| 资产 | 登记字节数 | 来源与限制 |
|---|---:|---|
| `gvhmr_siga24_release.ckpt` | 163508011 | 完整 SHA 与 URL 见[资产清单](../environments/third-party-assets.json) |
| HMR2 `epoch=10-step=25000.ckpt` | 2709494041 | 同上 |
| `vitpose-h-multi-coco.pth` | 2549075546 | helper 使用固定完整 SHA 检查 |
| `SMPLX_NEUTRAL.npz` | 108752058 | [官方获取入口](https://smpl-x.is.tue.mpg.de/)与[模型条款](https://smpl-x.is.tue.mpg.de/modellicense.html)，按账户许可取得 |
| `yolo11n-pose.pt` | 6255593 | 已登记文件 SHA，精确上游 release 与原下载记录仍未确定；[模型族说明](https://docs.ultralytics.com/models/yolo11/) |

GVHMR／HMR2／ViTPose 的历史下载链固定 Hugging Face 镜像修订 `21b32d5389e2e59c0737d4c4095bbc0b8c23f66b`，按镜像 LFS SHA 核验下载字节，缺少官方 Drive 发布者散列，不能写成官方认证相同字节。人体映射、回归器、均值和顶点编号等小型数据也属于完整依赖；仅复制 Python 文件不足以恢复运行。

SMPL-X 的研究引用为 Georgios Pavlakos 等，*Expressive Body Capture: 3D Hands, Face, and Body from a Single Image*，CVPR 2019；[官方项目与引用](https://smpl-x.is.tue.mpg.de/)提供作者及论文信息。

## 历史 GTSAM 构建资源

| 依赖 | 登记身份与缺口 |
|---|---|
| GTSAM | conda-forge `gtsam-4.2.2-py311h69872ac_0`，URL／SHA 继承 conda record；BSD 元数据差异保留，[官方仓库](https://github.com/borglab/gtsam) |
| Eigen | vendor `eigen-5.0.1-h5112557_0`，Eigen/Core 含 MPL-2.0；完整包身份与全部许可未核验 |
| Boost | vendor `libboost-headers-1.90.0-h57928b3_1`，随包 BSL-1.0，[官方文本](https://www.boost.org/LICENSE_1_0.txt) |
| pybind11 | vendor `pybind11-global-3.0.3-pyhc8003f9_0`，随包 BSD 三条款；源提交与 archive SHA 未确定 |
| oneTBB | runtime `tbb-2023.1.0-hdcfe883_0`，headers 2023.1.0／interface 12190，[官方发布](https://github.com/uxlfoundation/oneTBB/releases/tag/v2023.1.0)，Apache-2.0；历史盘点未验证 ABI |

这些是历史独立构建身份，不是当前 native LM 的完整依赖表。保全源码和清单见[环境入口](../environments/README.md)及[原生 recipe](../environments/native-build-recipes-observed.json)。

## 已知缺口

Windows 全套人体依赖的重新安装与端到端推理仍待验证。部分上游依赖定义包含 Linux 专用 wheel。各模型、人体组件和嵌入数据的许可闭合程度分别判断；来源登记不授予额外再分发或商业权利。
