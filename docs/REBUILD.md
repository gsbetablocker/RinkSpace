# 实现状态

本页汇总 `rebuild` 分支中已实现的公共能力与待补齐的工程缺口。数值算法见 [SOLVER.md](SOLVER.md)，调用签名与数据格式见 [INTERFACES.md](INTERFACES.md)，原生库构建见 [native/README.md](../native/README.md)，画面与物理验收标准见 [VALIDATION.md](VALIDATION.md)。

<a id="能力概览"></a>
## 能力概览

| 模块 | 已实现能力 | 当前边界与待完成项 |
|---|---|---|
| 几何与参数 | Python 领域模型、CPU／GPU 共享几何；冰面、连续超椭圆围挡、固定交点、广告模板与展开面安装；共同 `ParameterState` | 默认场景冻结，需显式开启共享场景优化方向 |
| 物理相机 | 安装参考姿态、双转轴、杆臂、轴间距、随变焦入瞳与光学畸变、滚动快门读出时间；连续 `pan / tilt / log(f)` 三次样条及隐式行曝光求根 | 各赛事机位的物理安装与内参需按本场证据标定 |
| 多镜头与多机位 | 逐行指定相机 ID，分镜头独立运动块、同安装共享 rig、跨机位显式光学/读出耦合 | 切镜处运动独立，不跨切镜平滑连接 |
| GPU 线性化 | 相机、共享场景与曲线 station 的稀疏导数；支持原始逐点像素目标 `0.5 * sum(du² + dv²)`、显式相关组 `W`／Huber 目标及有理曲线精确查询 | 逐点模式与相关模式通过不同 API 显式选择 |
| GPU 连续 LM | 局部连通块消元、cuDSS 稀疏分解、物理边界联合可行步、真实目标接受／拒绝；支持安全停止与同 handle 继续求解 | 跨进程完整优化器磁盘 checkpoint 恢复尚未实现 |
| 输入准备与回放 | 源身份、整数 `PTS`、观测关联校验、`prepare`／`review` CLI 及同模型原生时间回放 | 统一数据集 `rinkspace solve/resume` CLI 与增量准备缓存尚未实现 |
| 来源读取 | 原片 RGB 边界/材料/拓扑读取、既有源库导航及显式候选准入开关（`enable_candidate_admission`） | 默认关闭自动候选准入；全节目全自动取点仍待验证 |
| 人体与鞋刀拟合 | 连续 SMPL-X 人体 + 选手独立 `SkateBinding` 刚性双鞋刀联合求解、动作精修、同源 3D 播放器与原片回投交付 | 详见 [人体与鞋刀模块说明](../calibration/program_tracking/body_tracking/README.md) |

## 当前赛事样本

[安卡拉 2026 赛事](../events/ankara_2026/README.md) 使用四套短节目（62 个镜头、33,688 个原生曝光）联合建场并冻结共同冰场 `lane4_side_1118`，另在同一冰场上完成 Stefania GLADKI 与 Inga GURGENIDZE 短节目的相机定位，以及四套短节目的连续人体与鞋刀轨迹重建。无原片环境下的离线技术审阅样本见 [GITHUB_REVIEW.md](GITHUB_REVIEW.md#冻结九镜头失败快照)。

## 原生几何与相机实现要点

- **冰面参数化模式**：
  - 严格名义模式（选项 `63`、`layout39`）：共享对称与共线关系在构造时精确成立。
  - 冰面容差模式（启用选项 `64`，合计 `127`、`layout146`）：在 39 项名义参数后增加 107 个 `[-0.01, +0.01]` 归一化有界偏差，保留图元接线与嵌套拓扑。
  - 自由冰面模式（`ice_metric_freedom.schema`）：选项 `255`、`511`、`1023` 对应 `free_ice_metric.v1`／`v2`／`v3`（布局 `146`、`147`、`155`），移除百分比盒及选定的等距/对齐限制，保留正尺寸、圆环嵌套与连接拓扑。安卡拉当前场地使用 [crease_offset_1118.json](../events/ankara_2026/scene/field/crease_offset_1118.json)（`v3`）。
- **场景按需编译**：`NativeSceneGPU` 仅将当前输入引用的路径装入 GPU 问题，完整库存由场景模型维护；冰面、围挡、固定交点和已定位广告共用同一套 C++／CUDA 几何定义。
- **隐式滚动快门与画外投影**：`project_motion` 求解隐式行曝光方程并在认证唯一根上微分，时间有效域覆盖完整读出 halo（端点三次多项式延拓）。在有效深度与光学域内的有限画外投影正常参与残差与求导，图像矩形仅在渲染显示时裁切。
- **相机局部流形与运动包络**：基础相机局部 chart 为每机位 27 维（启用广角 Brown 扩展时为 31 维）。三次样条的速度、加速度与 jerk 边界通过各区间解析极值检查，覆盖帧间与完整曝光 halo。

## 目标、约束与求解生命周期

- **线性化入口**：`configure_pixel_linearization` 直接累计原始像素平方残差；`configure_linearization` 启用相关组白化算子 `W` 与按有效秩归一的组级 Huber；原始图像剖面查询使用 `configure_profiles(mode="exact")`。
- **可行步与曲线精修**：C++ 连续控制器循环执行线性化、局部消元前加阻尼、cuDSS 求解、物理边界可行步回缩及真实目标评估。独立曲线点支持 `refine_curve_stations(mode="global"|"local")` 及候选判定前的 `profile_trial_stations`，共享材料点保持共同局部身份。
- **停止判据与状态导出**：控制器基于约束切锥投影梯度、KKT 残差、相对步长与真实代价下降判定停止，区分梯度收敛、步长与代价收敛、浮点停滞、代价进展停滞及调用者安全停止（`request_stop()` 或回调返回 `False`）。同一 handle 再次调用 `solve()` 可保留接受状态与阻尼继续；`export_state()` 导出 rig、控制点、station 与场景参数。

<a id="人体局部拟合执行层"></a>
## 人体与鞋刀拟合执行层

<a id="body-skate-fit"></a>
### 公共人体与鞋刀拟合架构

各节目采用连续运动状态（`AbsoluteMotionState` / `ProgrammeMotion`）与随同侧三轴踝关节运动的刚性鞋刀绑定（`SkateBinding`），由 `MountedProgrammeMotion` 与 `ProgrammeMotion`（统一查询接口 [`registered_motion.py`](../calibration/program_tracking/body_tracking/registered_motion.py)）向拟合求解、本地 3D 播放器与全片原片回投提供同一时刻的三维人体蒙皮、双鞋刀实体与系统质心。

回放导出与原片同源时钟核验通过 [mounted_replay.py](../calibration/program_tracking/body_tracking/mounted_replay.py)、[programme_world_player.py](../calibration/program_tracking/body_tracking/programme_world_player.py)、[deliver_native_body_review.py](../events/ankara_2026/tools/deliver_native_body_review.py) 与 [review_delivery.py](../calibration/program_tracking/body_tracking/review_delivery.py) 完成。模块分工说明见 **[连续人体与鞋刀拟合模块说明](../calibration/program_tracking/body_tracking/README.md)**。

<a id="工程检查"></a>
## 工程检查

- 基础合成测试与环境检查见 [README.md](../README.md) 与 [MAINTENANCE.md](../MAINTENANCE.md)；原生 C++／CUDA 编译与单元测试见 [native/README.md](../native/README.md)。
- 稀疏求解容量基准可使用 `scripts/benchmark_gpu_sparse.py` 在驻留连续 LM 接口上构造合成问题，记录矩阵规模、显存占用与迭代耗时；单窗口评估脚本见 `scripts/evaluate_g1.py`、`evaluate_g2.py`、`evaluate_g3.py`、`evaluate_g4.py`。

## 待补齐的工程缺口

- 完整优化器内部状态的磁盘 checkpoint 落盘与跨进程严格恢复，以及统一数据集 CLI `rinkspace solve` / `rinkspace resume`。
- `prepare` 阶段的增量依赖缓存。
- 全节目全自动特征取点准入闭环，以及相机物理参数、绝对米制尺度和跨赛事转播的独立标定验证。
