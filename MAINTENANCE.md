# 维护与开发

公开阅读从 [README](README.md) 开始。本页维护工作入口、本机工具和路径解析；存储边界与 Windows 路径限制见 [AGENTS.md](AGENTS.md)。

<a id="work-entry"></a>
## 工作要求与入口

| 内容 | 正文位置 |
|---|---|
| 用户明确的项目长期协作、存储与证据边界 | [AGENTS.md](AGENTS.md) |
| 原片、机位接入、场地拟合范围、广告几何 | [BUILD_SPEC](docs/rink_model/BUILD_SPEC.md) |
| 赛事实体、取点定义、安装事实、参数 | 所属赛事；[安卡拉场景](events/ankara_2026/scene/README.md) |
| 单节目源时钟、镜头范围、输入与结果记录 | 所属节目，入口见[安卡拉赛事](events/ankara_2026/README.md) |
| 模块职责／数值算法／精确接口／已实现能力 | [ARCHITECTURE](docs/ARCHITECTURE.md)／[SOLVER](docs/SOLVER.md)／[INTERFACES](docs/INTERFACES.md)／[REBUILD](docs/REBUILD.md) |
| 启动、重启与续算 | [运行要求](docs/SOLVER.md#run-contract) |
| 完整镜头、独立证据、尺度与身体／接触验收 | [VALIDATION](docs/VALIDATION.md) |
| 公开资产整理、媒体与离线数据边界 | [GITHUB_REVIEW](docs/GITHUB_REVIEW.md#public-cleanup) |

项目规则按上表归属。历史任务交接和过程记录保存在本机，当前状态以明确登记的模型、程序和源证据为准。

## 本机工具与存储解析

启动脚本统一存放在 [launchers/](launchers/)。播放器入口、默认版本与操作见[使用说明](docs/RESULTS_3D_PLAYER_ZH.md)，当前结果与范围见所属节目入口。

| 工具 | 用途与边界 |
|---|---|
| [scripts/build_core.py](scripts/build_core.py)、[构建说明](native/README.md#构建与检查) | 原生 CPU／CUDA 构建；`--check-toolchain` 先检查原生子进程访问及现有工具，记录实际工具路径与版本 |
| [INSTALL_LOCAL.cmd](launchers/INSTALL_LOCAL.cmd)、[START_LOCAL.cmd](launchers/START_LOCAL.cmd) | 基础安装与本地服务；安装器选择 dev/acquisition，不含 advanced |
| [START_POINT_EDITOR.cmd](launchers/START_POINT_EDITOR.cmd)、[参数](launchers/START_POINT_EDITOR.ps1) | 指定 Dataset、Media、SourceMedia、Model、Port，编辑有源身份的观测 |
| [refresh_project_entry.py](scripts/refresh_project_entry.py) | 由赛事和节目版本登记生成本机结果面板 |
| [START_FAST_SOLVER.ps1](launchers/START_FAST_SOLVER.ps1)、[solver_runtime](calibration/solver_runtime/README.md)、[rinkfit](calibration/rinkfit/README.md) | 历史后端／样本入口；只能按相符的输入、完整状态和 profile 使用，不代表新引擎已支持 solve/resume |

共享映射为 [storage.defaults.json](configs/storage.defaults.json)。新机器可复制 [storage.example.json](configs/storage.example.json) 为受忽略的 `configs/storage.json`，填入绝对 Data 根，或设置 `RINKSPACE_DATA_ROOT`。显式 `AssetStore(root, data_root=...)` 优先于环境变量和本机文件；未配置 Data 时，通用工作台使用受忽略的 outputs，pytest 缓存使用系统临时目录。

GPU Python 环境位于 Data 的 `runtime_tools/vision_cuda`、`runtime_tools/body_cuda`，人体上游运行资源位于 `runtime_tools/body`，通用预训练权重缓存位于 `cache/pretrained`。运行入口通过同一 AssetStore 映射解析；OneDrive 保存依赖定义、来源记录与赛事最终模型，不保存这些大型运行副本。

原生库、cuDSS 和历史 Ceres 运行副本分别位于 Data 的 `runtime_tools/native_core`、`runtime_tools/cudss` 和 `runtime_tools/ceres`。旧地址在共享映射中保留；源码、构建身份、补丁与许可仍在 OneDrive。历史 source_datasets 审阅页面按 `AssetStore.review_page()` 定位到 Data/results，旧页面精确路径也可通过同一映射查询。

source-edge 的运行库与链接中间文件位于 `Data/runtime_tools/program_tracking_native`，历史路径由共享映射解析。构建脚本通过各自 `RS_BIN` 指定导入库位置。配置 Data 后，基础 Python 位于 `Data/runtime_tools/local_python`，安装与启动脚本使用同一存储配置。本机旧 `.venv\Scripts\python.exe` 和激活命令仍可调用同一环境。未配置 Data 的工作区可在项目内安装 `.venv`。

历史文件迁移由 Data 中 `maintenance/publication_20261103/native_artifact_moves.json` 和 `maintenance/publication_20261104/onedrive_archive_moves.json` 定位。人体复核源码与原件身份见[来源索引](events/ankara_2026/programmes/okada_mei_sp/body_verification_sources_1103.json)；其中 `source_helpers/` 的历史脚本带有固定路径和顶层写入操作，按索引说明显式运行。

2026-11-19 归档的工作报告和原文见 Data 的 `maintenance/publication_20261119/archive_manifest.json`。金书贤节目相机试验的旧路径、SHA-256 和 Data 地址见[相机试验归档](events/ankara_2026/programmes/jin_shuxian_sp/camera_trial_archive_1113.json)。历史单镜头快捷方式原文保存在 Data 的 `maintenance/launchers_20261105`，实际操作使用通用点位编辑器。

`AssetStore.project_entry()` 定位到 `Data/workbench/START_HERE.html`。本机 Web `/` 在面板存在时显示版本导航，否则显示通用工作台。刷新器从[赛事暂定最终版指定记录](events/ankara_2026/scene/current_fit.json)读取联合登记，再按其实际覆盖的节目显示场地版本、源区间、回放和视觉验收状态，不按文件日期猜测。历史页面原文保存在 Data 的既有文档归档，片段取点页从面板的历史审阅区或对应数据集入口读取。

场景历史资产与导入／安装中间文件的旧路径、SHA、字节数和 Data 地址见[归档映射](events/ankara_2026/scene/archive.json)。`AssetStore(root).resolve(old_path, must_exist=True)` 查询原件；原件内部相对引用仍以原项目目录为基准，经同一 AssetStore 解析。共享 `legacy_paths` 与本机设置按键合并，本机同名项优先。当前场景求值、prepare/review 和公开测试不要求这些历史原件存在。

四节目的现用联合输入位于 Data 的 `events/ankara_2026/scene/s14_boards_1118/`，包含指定版检查点、62 镜头的准备观测和源包。`input_locations.json` 记录旧址、现址及 SHA-256。联合工具读取迁移后的 setup 时校验源登记和迁移版的文件身份。共同场景的模板位置见[场地资源映射](events/ankara_2026/scene/field/crease_offset_1118.assets.json)。 Ad13／26 的冻结身份继续读取 Data 中登记的原件，公开[数值副本](events/ankara_2026/scene/ad13/assets_1028.json)的身份见[公开派生登记](configs/privacy_derivatives.json)。

冈田芽衣的连续轨迹查询使用节目 Data 的 `source_work/body_prepared/`。修订观测地址见其中的 `observation_revisions.json`，全节目鞋刀源观测位于同级 `source_work/body_skate_whole_1115.json`，按原有身份和路径映射读取。

[人体回投交付](calibration/program_tracking/body_tracking/review_delivery.py)支持合并分片和整片编码。按源时间基逐帧通过校验并核对参数身份后，按同一节目、原片、曝光序列与审阅类型登记交付。历史在相应 Data 节目的 `body_review_history.json`。已合并分片和过时审阅产物的回收以[保留与清理实现](src/rinkspace/review/body_storage.py)为准，现用回放、对照及正在播放的共享缓存受保护。

本机维护证据在 Data 的 `maintenance/cleanup_20261123/verification.json`。此次移出 OneDrive 的原文、证据 ZIP 和历史参数按 `maintenance/publication_20261123/archive_manifest.json` 定位，可用旧路径和 SHA-256 核对。

旧地址别名见 [path_aliases.json](configs/path_aliases.json)，ResourceRegistry 的适用范围见[资源接口](docs/PORTABLE_RESOURCES.md)。

## 开发与公开检查

```console
python -B scripts/check_onedrive_paths.py
python -B scripts/check_github_readiness.py --data-root <外部Data绝对路径> --output <Data内报告绝对路径> --review-only
```

路径检查包含被忽略的环境和缓存；公开检查报告写 Data。修改功能时选择相关测试，基础范围见 README，依赖见[环境说明](environments/README.md)。公开内容、数据身份和许可分别按 [GITHUB_REVIEW](docs/GITHUB_REVIEW.md)、[LICENSE](LICENSE.md) 与[许可核查](docs/LICENSING_REVIEW.md)核对。
