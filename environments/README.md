# 按能力准备环境

使用 Python 3.11 或更新环境。下表按所需功能列出依赖。赛事素材、外部权重和未随仓库发布的运行库需要另外准备。许可见 [LICENSE](../LICENSE.md)，资产来源见[第三方说明](../docs/THIRD_PARTY_ASSETS.md)。

| 能力 | 安装或准备 | 范围 |
|---|---|---|
| 离线审阅归档 | Python 标准库，运行 `scripts/read_offline_review.py` | 不解码视频、不执行归档代码 |
| 基础几何、运动、拼接、合成 demo | `python -m pip install -e ".[dev]"` | 基础测试见根 README |
| 公开单节目报告 | `python -m pip install -e ".[reports]"` | 仅额外安装 SciPy，见[复算步骤](../docs/REPRODUCE.md) |
| 高级 CPU 数值 | `python -m pip install -e ".[dev,advanced]"` | 增加 SciPy、quadprog、Clarabel；具体模块可能另需 native 库 |
| 采集 | `python -m pip install -e ".[acquisition]"` | 增加 yt-dlp，素材使用仍遵循来源条件 |
| 媒体工具 | PATH 中的 ffmpeg／ffprobe | `doctor` 报告实际路径 |
| 当前 native CPU | C++17 编译器、CMake，运行 `scripts/build_core.py` | 同一几何与相机前向；[构建说明](../native/README.md) |
| 当前 native CUDA／连续 LM | MSVC、CUDA；连续求解另需 cuDSS | 自有 C++／CUDA 路径，完整磁盘恢复尚未实现 |
| 视觉 GPU | 兼容的 NVIDIA 驱动、CUDA 版 PyTorch 和所选视觉权重 | [运行验证记录](gpu-local-validation.json)覆盖包导入和已登记模型加载 |
| 三维结果播放器 | [安装脚本](install_viewer3d.ps1)、[固定依赖](requirements-viewer3d.lock.txt) | Windows x64 / Python 3.11；CPU Torch 与 AITViewer；[使用说明](../docs/RESULTS_3D_PLAYER_ZH.md) |
| 人体 | 按所选流程准备 GPU Python 环境、人体模型和上游源码 | [上游与补丁身份](body-upstream-provenance.json)。完整推理及部分编译扩展仍待验证 |
| 历史 Ceres 后端 | [rinkfit](https://github.com/gsbetablocker/RinkSpace/blob/55ebfc07cc4e1bae2a3a9f560586adf0de467dd7/calibration/rinkfit/README.md)、[solve2](https://github.com/gsbetablocker/RinkSpace/blob/55ebfc07cc4e1bae2a3a9f560586adf0de467dd7/calibration/solve2/native/README.md)、[原生 recipe](native-build-recipes-observed.json) | 与当前 native LM 的构建和状态合同分别解释 |
| 历史 GTSAM | [独立候选配置](gtsam-reconstruction-candidate.yml) | NumPy 1.26／GTSAM 4.2.2 栈，与主 NumPy 2.x 分开，候选未验收 |

Windows 可运行 [INSTALL_LOCAL.cmd](../launchers/INSTALL_LOCAL.cmd) 安装 dev／acquisition，也可以按 [README](../README.md#快速试用) 手动安装。外部资源的配置见[开发说明](../MAINTENANCE.md#配置外部输入与输出)。setuptools 发现 `src` 下的包，`calibration` 中的历史模块需要完整源码 checkout。

S01 全身／足鞋／开头优化入口使用 SciPy 的 `least_squares(callback=...)` 保存已接受状态。该接口从 [SciPy 1.16.0](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html) 提供，是 `advanced` 的依赖下限。

## 视觉、人体与播放器依赖

视觉与人体流程可使用不同的 Python 环境。视觉流程需要所选 SAM2／YOLO 权重，人体流程按需使用 GVHMR、PyTorch3D 等上游依赖。ViTPose 的默认加载入口见 [run_vitpose_h.py](../calibration/program_tracking/body_tracking/source_helpers/run_vitpose_h.py)。

系统 NVIDIA 驱动与 CUDA 工具链需安装兼容版本。验证报告中的包版本及模型加载结果对应记录中的测试环境。[GPU 验证记录](gpu-local-validation.json)

FootMR、CoTracker 的固定源码子集、逐文件 SHA、FootMR 的命名空间适配及 RTMW／FootMR／CoTracker 权重来源保存在 [body-runtime-sources.json](body-runtime-sources.json)。[prepare_body_sources.py](prepare_body_sources.py) 默认只检查现有文件；追加 `--fetch` 才取得缺失的固定版本源码。示例路径请替换为你选定的外部资产目录的绝对路径。

~~~console
python -B environments/prepare_body_sources.py --data-root <外部资产绝对目录>
python -B environments/prepare_body_sources.py --data-root <外部资产绝对目录> --fetch
~~~

该入口恢复当前选用的源码子集与接线，不表示完整人体环境已在空白机器验证。上游及权重许可分别见[第三方记录](../docs/THIRD_PARTY_ASSETS.md)。

连续 GPU LM 需要兼容的 CUDA、cuSOLVER 与 cuDSS。现有构建记录使用 cuDSS 0.8（CUDA 13）。包装脚本用 `--cudss <目录>` 选择安装目录，直接调用 CMake 时用 `-DRINKSPACE_CUDSS_ROOT=<目录>`。实际使用的库以构建和运行清单为准。[构建说明](../native/README.md)

当前原生库按[构建说明](../native/README.md)生成。历史 Ceres 和 source-edge 入口需要匹配其构建清单的库。[历史构建记录](native-build-recipes-observed.json)

三维播放器的固定依赖和许可证据见 [viewer3d-provenance.json](viewer3d-provenance.json)。默认窗口使用 Pyglet；锁文件仍保留 AITViewer 声明的 Qt 依赖，实际条件见[许可核查](../docs/LICENSING_REVIEW.md#viewer3d)。

## ExMR 相机坐标短段对照

当前固定 ExMR `eac72e47339b404c0443f5fb323412e2ce432410`。外部源码和模型按固定修订准备。附加依赖见 [requirements-exmr-extra.txt](requirements-exmr-extra.txt)。[prepare_exmr_assets.py](prepare_exmr_assets.py) 默认核验，`--fetch` 才下载固定资产。需授权的资产应通过对应服务取得。HaMeR token 路径仅实例化原版 backbone/head，不需要实例化 MANO 网格或渲染器。

ExMR局部补丁保留[上游完整许可和署名](third_party_licenses/EXMR_LICENSE.txt)，适用教育／研究／非营利用途及衍生修改非商业条件；不是项目通用许可。下载资产的固定revision/SHA见[固定依赖索引](../events/ankara_2026/programmes/okada_mei_sp/spin_models_1104_audit.json)，模型字节与第三方完整实现不分发。

[apply_exmr_camera_patch.py](apply_exmr_camera_patch.py) 核验固定提交及文件内容，`--apply` 应用 [camera-only 补丁](exmr_camera.patch)。返回出口位于 world 分支之前，保留足细化前／后和最终相机 SMPL-X，禁止同时开启世界后处理、贴地或平滑。[exmr_prior.py](../calibration/program_tracking/body_tracking/exmr_prior.py) 的 prepare/keypoints/sam/hands/infer 分阶段复用已知人物、原始 PTS 和相机；SAM 原生 MHR 输出与特征一并保存。原始人物框分别按 SAM/ExMR 原生规则处理，不复用 GVHMR 已扩大的方框作为原始检测框。

对照入口 [run_exmr_comparison.py](../scripts/run_exmr_comparison.py)通过同一性能包装器执行 profile／compare／replay，共享 S01 体型和鞋刀；每个网络使用自身姿态初值，重放读取对应 case 身份和初值。25Hz 输入与原生 50Hz 显示曝光按整数 PTS 对应，节奏适配未标定。[播放器入口](../launchers/START_3D_SPIN_MODELS.cmd)及[节目结果绑定](../events/ankara_2026/programmes/okada_mei_sp/spin_models_1104_audit.json)给出已保存对照的范围与限制。Windows／Python 3.11／Torch 2.7.1 的运行范围为 camera-only 子链，官方完整 demo 的空白环境重建仍未验证。

## 人体求解执行优化

`absolute_motion_v2` 入口已接入同关节三轴 GPU 扰动批处理、曲线/固定参考值复用、按需导数、旋转小块及五曝光节点 CSR 装配。只有人体图像观测的块仅生成被消费的 COCO 导数；独立鞋刀图像、内腔、鞋口、抓握和软冰面因子保留。

`ContinuousJoint` 默认使用 [body_linear_solver.py](../calibration/program_tracking/body_tracking/body_linear_solver.py)的稀疏直接 GN 方向，保留 SciPy TRF 的缩放、边界、正则化及接受规则；正规系统残差检查失败或算子不支持时回退 LSMR。其他问题默认仍为 LSMR；程序化设置 `problem.linear_solver_backend='lsmr'` 可选原路径。测量按固定输入与接受步数限定比较范围，不推广到其他求解阶段。[实际记录](../events/ankara_2026/programmes/okada_mei_sp/body_performance_1105_audit.json)保留原始计时边界、逐项 CSR 差异、CPU/GPU计数及原版报告缺项；现有 A/B 参数不因代码更新而重新拟合。

[性能启动入口](../scripts/run_body_performance.py)给现有 Python 求解命令设置子进程环境，原参数原样传递。切换原生库时使用独立候选目录和已有参数作 warm-start，使旧目录的输入记录保持原样。例如将当前时序入口及其已有参数接在后面：

~~~console
python -B scripts/run_body_performance.py scripts/run_opening_timing.py --root <已准备输入目录> --output <新输出目录> --stage fit --warm-start <已有参数.npz>
~~~

`--backend` 未指定时读取所选 profile 的 `default_backend`，旧 profile 缺该字段时默认使用 CPU。`--profile` 选择执行配置，`--show-command` 打印子进程命令和设置。示例配置列出 CPU 投影库引用和线程设置。[性能配置示例](body-performance-local.json)

`--backend hybrid` 在兼容的 CUDA Python 环境中执行，所用环境设置为 `RINKSPACE_BODY_BACKEND=cpu`、`RINKSPACE_BODY_LOCAL_DERIVATIVES=analytic`、`RINKSPACE_BODY_COMPATIBILITY_BACKEND=cuda_resident`。GPU 仅驻留执行 native55 FK、选中皮肤及所有活动列的精确正负扰动兼容性消费者，覆盖足腔和鞋口；身体解析导数、相机、CSR 与 TRF 仍在 CPU；默认内层 LSMR，连续绝对状态可选择下述稀疏直接解法。该模式当前要求单窗口和冻结的17个共享鞋参，运行守卫拒绝不支持的布局。CPU 模式显式选择 CPU 兼容块，避免继承父进程的 GPU 设置。

原 `--backend cuda` 保留一个 FP64 compact FK／LBS CUDA adapter，兼容块仍使用 CPU；它与 hybrid 的执行范围不同。两者需要支持优化 callback 的 SciPy 1.16 或更新版本。轻量附加依赖见 [requirements-body-performance.txt](requirements-body-performance.txt)。

该入口复用全身、鞋体、开头及其派生问题，不改相机记录、观测、损失、参数布局和停止条件。移除启动包装即可回到原执行配置；环境只作用于新子进程，已有运行不会切换。新库可用 `python -B scripts/build_core.py --out <新构建目录> --generator Ninja --openmp`重建。

全节目人体拟合使用[连续轨迹后端](../calibration/program_tracking/body_tracking/trajectory_backend.py)和相符的节目 prepared 数据。该后端的 `--gpu-linear` 选择 cuDSS 线性路径，单窗口包装器的 `--backend hybrid` 控制兼容性扰动执行位置。全节目运行参数可用 `python -B -m calibration.program_tracking.body_tracking.trajectory_backend --help` 查阅。实际输入与同状态性能对照见[全节目复核源码](../calibration/program_tracking/body_tracking/source_helpers/action_1107/README.md)。

完整 Joint 测量入口为 [profile_contact_solver.py](../scripts/profile_contact_solver.py)，覆盖身体、足鞋／鞋口兼容性、冰面、支撑图像和当前抓握因子。`--kind current_spin`读取已有初值、观测与检查点，默认 `--operation evaluate` 只测一次 fresh 完整 Jacobian。

| 参数 | 对应已有输入 |
|---|---|
| `--base-root`、`--case-root` | S01 共享模型根与已准备的片段目录 |
| `--state`、`--initial` | 固定身份一致的当前参数及初始参考 |
| `--support`、`--grasp-relations`、`--grasp-geometry` | 原有支撑与抓握证据，不在测量时重建 |
| `--output` | 新的输出目录 |
| `--backend cpu --workers 12 --native-threads 4 --blas-threads 1 --local-derivatives analytic --compatibility-backend cuda_resident` | 明确选择当前混合测量路径；探针自身 CLI 设置优先于外层包装 |

完整求解须显式使用 `--operation solve`，并提供既有 `--run-policy`、固定原 GVHMR 的 `--quality-baseline` 及实测 `--jacobian-seconds-hint`；`current_spin` 要求冻结共享鞋参。参数的完整定义见该脚本 `--help`。

已保存的同输入性能数据见[完整 Joint 测量](../events/ankara_2026/programmes/okada_mei_sp/body_performance_1104_audit.json)和[连续状态测量](../events/ankara_2026/programmes/okada_mei_sp/body_performance_1105_audit.json)。数值按各自硬件、输入、活动列与计时边界解释，单次 Jacobian、固定步数求解和完整拟合耗时分别比较；这些测量不构成人体或轨迹准确性验收。

旧 [profile_body_solver.py](../scripts/profile_body_solver.py) 的 `--kind` 支持 fullbody、boot、opening、motion、timing；`--state` 可指定检查点只读副本，其局部问题评估不代表当前完整 Joint。

## 基础检查与完整回归

~~~console
python -m rinkspace doctor
python -m rinkspace demo --out ../rinkspace-demo
python -m pytest tests/test_geometry.py tests/test_motion.py tests/test_mosaic.py tests/test_demo.py -q
~~~

基础范围仅使用合成数据。全体 pytest 还收集高级数值、native 和依赖历史资产的实验；缺失依赖或材料应如实报告，不能算通过。工程测试不替代[真实镜头验证](../docs/VALIDATION.md)。

## 环境与构建记录

| 记录 | 适用范围 |
|---|---|
| [CPU wheel 锁](requirements-cpu-validated-windows-lock.txt)、[安装脚本](install_cpu_isolated.ps1)、[smoke](smoke_cpu_environment.py) | Windows AMD64／Python 3.11 的固定 wheel；需指定外部资产目录和新 Python 环境目录 |
| [CPU 重建记录](reconstruction-validation.json) | 2026-10-11 的依赖、轻量数学和 CLI 检查，不含真实视频或 GPU |
| [历史观察版本](observed-python311-windows.json)、[数值依赖子集](requirements-solver-observed.txt) | 指定环境的历史观察版本 |
| [原生 recipe](native-build-recipes-observed.json)、[资源快照](runtime-dependencies-current.json) | 历史源码、编译配置与产物身份，不是当前库的重新认证 |
| [历史原生支持](native_support_preserved/round3_legacy/README.md)、[保全清单](native_support_preserved/round3_legacy/source_preservation_manifest.json) | reference_callback／oneTBB 等历史源码与构建身份 |

独立 CPU 安装使用 `-BasePython`、`-DataRoot`、`-EnvironmentDirectory`，可选 `-OfflineWheelhouse`；其他平台需单独验证。历史重建记录绑定当时源码。

## 历史后端与资源解析

`solver_runtime` 按原源码 SHA 和 `RINKSPACE_SOLVER_NATIVE_CACHE_ROOT` 中匹配的 build.json／DLL 加载，普通导入或求解不自动编译。Brown4 等 wrapper 固定历史身份，源码变更或公开派生字节不自动满足该合同，不能绕过校验或借用旧 DLL。具体 API 见[历史运行时](../calibration/solver_runtime/README.md)。

reference_callback 需要匹配的 Python／C++ ABI、GTSAM、Eigen、Boost、pybind11 和 oneTBB。原始构建、源码与许可保留原字节，README 说明历史接口。来源和文件身份见保全清单。原 smoke／scaling／第三轮报告未随仓库分发，不作为当前构建前置条件。

源身份、PTS、完整状态／profile、W、物理 guard 与库身份必须匹配所选历史运行。使用自己的目录准备外部资源。[配置说明](../MAINTENANCE.md#配置外部输入与输出)[ResourceRegistry](../docs/PORTABLE_RESOURCES.md)属于历史版本，当前使用 AssetStore。
