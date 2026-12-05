# 求解方法与运行要求

本文定义 RinkSpace 的共同数值模型、GPU 稀疏 LM 执行流程与运行规范。当前已实现能力见 [REBUILD.md](REBUILD.md)，精确调用签名与数据结构见 [INTERFACES.md](INTERFACES.md)。

## 1. 数值架构

生产求解器采用单一主线：**C++ 控制阻尼 Gauss–Newton / Levenberg–Marquardt（LM）生命周期；CUDA 计算共享几何、滚动快门相机投影、残差、局部导数与正规方程块累计；cuDSS 求解约化后的共享稀疏线性系统**。Python 仅负责数据准备、任务编排、结果保存与审阅组织。

之所以维护专用轻量 LM 控制器（而非在主循环中回调 Ceres `CostFunction`），是因为本问题需要在 GPU 上直接对相关观测组执行白化、局部连通块 Schur 消元与正规方程装配，避免每次评估在设备与主机/跨语言边界之间往返搬运逐点 Jacobian。Ceres 仅保留用于开发期小规模数值对照。

## 2. 数据边界与投影一致性

- 求解核心消费自包含的当前输入（`PreparedProblem` 或驻留数组），各实体与状态所有权见 [ARCHITECTURE.md](ARCHITECTURE.md#数据所有权)。镜头集合与处理区间从所属节目清单读取，公共核心不硬编码镜头数或赛事名称。
- 前向投影（`project` / 审阅回放）与残差评估调用完全相同的几何与滚动快门投影实现。
- 跨机位标量光学或读出耦合通过 [camera_coupling.py](../src/rinkspace/domain/camera_coupling.py) 直接映射到同一 native 保留参数列，不引入近似罚项。
- 原生保留参数线性模板先验（`rs_gpu_attach_priors`）：支持在同一 GPU 正规方程与非线性候选评估中直接注入最多 8 抽头的稀疏线性先验（覆盖 `kind=0` 运动样条加速度/jerk、图谱绝对位姿锚点、帧间光流桥接差分，`kind=1` 物理机位杆臂/主点/畸变/读出时间先验，以及 `kind=2` 冰面局部偏差零均值高斯先验），支持二次损失与标量 Huber 损失。

## 3. 共享场景参数化

世界坐标系定义冰面为 `Z = 0`，场地几何中心为原点，长边沿 `X` 轴。默认以单一长度规约 `L = 1` 定规；接入现场米制证据时僅增加单一全局比例因子，不独立拉伸 `X/Y`。

- **名义与容差/自由冰面**：严格名义模式由有类型几何构造器直接保证对称、共线与同心关系；冰面容差模式（`options = 127`、`layout146`）在 39 个名义参数后增加 107 个 `[-0.01, +0.01]` 归一化偏差并检查 206 个有限关系面；自由冰面模式（`options = 255 / 511 / 1023`，`free_ice_metric.v1 / v2 / v3`）移除百分比盒与选定的等距/对齐限制，保留正尺寸、嵌套顺序与共享接点拓扑（安卡拉场景配置见 [events/ankara_2026/scene/README.md](../events/ankara_2026/scene/README.md)）。
- **连续围挡与展开面广告**：围挡 $B(s, z)$ 采用真实超椭圆连续封闭表面；广告在围挡展开面上定义共享模板/尺寸与独立安装 `[s_origin, z_origin, rotation, width, height]`，可跨直段与弯段连续映射至三维空间。正尺寸采用对数参数化，嵌套半径采用正增量构造。
- **封闭图元类型**：`SceneDefinition` 仅接受封闭枚举（点、有限直线、圆/弧、围挡表面路径、印刷模板路径、固定交点及下表聚合生成器），编译期拒绝未知图元，不支持字符串表达式或动态脚本求值：

| 场景聚合类型 | 主要字段 | 生成的几何关系 |
|---|---|---|
| `PairedRows` | `row_count, x_f, x_r, y0, pitch, outer_radius, ring_ratios[], lane_width, lane_right_x, left_source_support[], centreline_support[]` | 靶圈共列/等距/配对、共同半径、Lane 中线过圈心与等宽 |
| `HockeyLayout` | `common_radius, blue_offset, goal_station[2], faceoff_inward[2], faceoff_half_span[2], crease_shape[2], trapezoid_goal_span, trapezoid_board_span, paint_frame` | 中心圆 `C0`、蓝线对称、争球圈、半椭圆球门区与对称梯形线 |
| `Board` | `length_gauge, width, height, corner_rx, corner_ry, corner_power, boundary_family` | 超椭圆连续闭合围挡及弧长展开表面 |
| `PrintTemplate` | `template_id, normalized_paths[], size_class_id, aspect_policy, measurement_definition` | 印刷图案外轮廓/内孔与共享尺寸类 |
| `PrintInstance` | `instance_id, template_id, station_s, height_z, rotation_sz, size_class_ref` | 展开面安装变换与三维围挡映射 |

- **交点、周期圆环流形与曲线 station**：确认的固定交点 `Intersection {parent_a, parent_b, branch, measurement_definition}` 由父实体共享几何与指定分支 `branch` 直接求交（落于真实有限支持域内），无逐帧自由 `station`。开启 `rs_gpu_enable_periodic_circles` 后，$2\pi$ 闭合冰面圆环（冰壶大本营圆环、中心圆与争球圈）在 $s \in \mathbb{R}/\mathbb{Z}$ 周期圆流形上直接求导与全局 station 搜索（无 $s=0/1$ 接缝卡滞）。其余有限曲线采样点的 `station` 仅在所属实体支持域内优化；跨帧跟踪的同一真实材料斑点共享同一个局部 `station` 变量。

## 4. 物理相机与隐式滚动快门

世界到相机变换为 $X_c = R_{cw}(t)\,(X_w - C_w(t))$，其中光心 $C_w(t)$ 由云台安装支点、双转轴旋转、轴间距、局部杆臂及随变焦入瞳偏移解析导出：

| 参数块 | 共享范围 | 优化策略 |
|---|---|---|
| 安装参考姿态 `SO(3)`、支点 `P`、pan/tilt 轴向、轴间距、杆臂 | 同一物理机位安装时期 | 跨镜头共享；按多视角几何可辨识性开放 |
| `pan / tilt / log(f)` 三次样条控制点（及可选 `roll`） | 单个连续镜头（Shot） | 按 `ActiveSet` 开放，切镜处完全断开 |
| 主点、纵横比、skew、径向/切向畸变及随变焦曲线 | 同一物理相机/镜头组 | 按覆盖焦段与几何约束逐族开放 |
| 滚动快门读出时间 $\tau$、方向与参考时刻 | 源成像模式/机组 | 跨同机组镜头共享或按源规格固定 |
| 广播像素域变换（crop / resize） | 源视频媒体登记 | 由 `source_id` 引用媒体元数据固定解析 |

- **Rig 与 Shot 关键字段**：
  - `Rig`：`rig_id, installation_id, coordinate_frame_id, mount_family, reference_rotation, pivot_world, pan_axis, tilt_axis, lever_camera, axis_spacing, pupil_model, sensor_geometry, lens_family, lens_coefficients, zoom_reference, readout_mode`。
  - `Shot`：`shot_id, rig_id, source_id, first_pts, stop_pts_exclusive, reference_pts, native_time_base, spline_knots, pan_controls, tilt_controls, log_f_controls, optional_roll_controls, readout_padding, active_block_ids`。曝光时刻严格由整数 `PTS` 减参考 `PTS` 后乘有理 `time_base` 计算。
- **样条增结（Outer Refinement）**：LM 内循环期间保持样条结点与稀疏图固定；外层增结先执行保持当前轨迹不变的精确结点插入，再开放新自由度并更新 `FactorPlan` 与 cuDSS 符号分析。
- **隐式滚动快门求根**：全局快门源直接使用帧参考时刻；滚动快门源满足行曝光时间 $t(v) = t_{\mathrm{ref}} + \tau \cdot \mathrm{row\_fraction}(v)$，前向算子局部求解不动点方程 $v = \pi_y(X, t(v))$ 并通过隐函数定理计算精确导数。若行根不唯一、超出读出 halo 时间支持或深度/光学域非法，直接拒绝该候选步。读出时间改变跨越样条结点区间时，重新计算支撑并集与稀疏符号结构。

## 5. 观测准入与目标函数

观测准入规则见 [BUILD_SPEC.md](rink_model/BUILD_SPEC.md#observation-eligibility)。还原具体节目时全片有效原始观测全部进入目标函数（零留出）。原生求解器支持显式选择以下两类数据目标之一：

1. **逐点原始像素目标**：
   $$F(\theta, u) = \frac{1}{2} \sum_i \|\mathrm{project}_i(\theta, u_i) - uv_i\|_2^2$$
   直接使用源像素残差，不引入协方差白化或稳健降权。

2. **相关组白化与稳健目标**：
   $$F(\theta, u) = \frac{1}{2} \sum_g \rho_{\mathrm{rank}(g)}\!\left(\|A_g r_g(\theta, u)\|_2^2\right) + \frac{1}{2} \|r_{\mathrm{motion}}(\theta)\|_2^2 + \frac{1}{2} \|r_{\mathrm{measured\_prior}}(\theta)\|_2^2$$
   其中 $A_g$ 为相关组白化矩阵（保持行序、单位与有效秩 $d = \mathrm{rank}(g)$），按有效秩归一的组级 Huber 定义为 $\rho_d(s) = d \cdot \mathrm{huber}(s/d, \delta)$（当 $a \le \delta^2$ 时 $\mathrm{huber}(a, \delta) = a$，否则为 $2\delta\sqrt{a} - \delta^2$）。运动平滑先验对 `pan / tilt / log(f)` 的二阶时间导数在连续时间域积分，使先验强度不随样条结点加密而改变。IRLS 权重 $\rho'$ 在每次接受新状态并重线性化时更新，在同一线性化的拒绝重试中保持固定，候选接受判定始终评估真实非线性目标 $F$。

### 统一因子目录

所有残差项统一注册在同一个 `FactorKind` 表中：

| 因子类型 | 原始残差维数 | 依赖参数块 | 局部可消元维数 | 域失效条件 |
|---|---:|---|---:|---|
| 固定点 / 确认交点投影 | 2 | 父级 Scene 块、Rig、对应 `PTS` 支撑的 Shot 控制点 | 0 | 交点超出有限支持、深度或 RS 求根失败 |
| 有限冰面曲线采样 | 2 | 曲线 Scene 块、Rig、Shot 支撑、曲线 `station` | 1（跨帧同材料点共享） | `station` 越界或图元退化 |
| 围挡 / 广告固定角点 | 2 | Board、`PrintTemplate/Instance`、Rig、Shot 支撑 | 0 | 展开面映射或投影域失败 |
| 围挡 / 广告轮廓采样 | 2 | 上述块及所属轮廓 `station` | 1 | 跨错轮廓或越出有限支持 |
| 相机运动二阶导积分 | 按求积节点与通道 | 同一 Shot 支撑的样条控制点 | 0 | 跨切镜连接或时间尺度不匹配 |
| 实测物理先验 | 测量有效秩 | 对应的 Scene / Rig / Lens / Scale 块 | 0 | 单位或安装时期不一致 |

## 6. 初始化与活动变量集（ActiveSet）

初始化读取指定状态，保留相机、几何、源时钟与观测身份。通过配置 `ActiveSet` 控制当前开放的场景、安装、光学或运动自由度，在同一个驻留模型上按需固定或解锁参数列，并显式记录长度/参考角规约。

## 7. LM 迭代、局部消元与收敛判据

将局部 `station` 变量记为 $l$，全局保留变量（相机、运动控制点、共享场景）记为 $q$。**LM 阻尼在局部 Schur 消元之前加入**：

$$A = H_{qq} + \lambda D_q, \qquad C = H_{ll} + \lambda D_l$$
$$S = A - H_{ql} C^{-1} H_{lq}, \qquad \mathrm{rhs} = -g_q + H_{ql} C^{-1} g_l$$

局部变量按相关连接构成的连通分量在 GPU 上分块消元（小连通块直接/批量 Cholesky 消元，过大连通块保留在全局系统中），随后由 cuDSS 求解稀疏对称正定系统 $S\,\Delta q = \mathrm{rhs}$ 并回代恢复 $\Delta l$。有界参数与有限 `station` 采用活动集与联合 Schur 度量恢复可行步，并以**实际施加的可行步长**计算二次模型预测下降量 `predicted`：

```cpp
while (!stop_requested && !converged) {
    auto lin = gpu.linearize_and_reduce(problem, accepted_state);
    for (;;) {
        auto damped = damp_before_elimination(lin, lambda, active_bounds);
        auto step = cudss.factor_and_solve(damped.reduced_system);
        recover_local_step(damped, step);
        auto trial = retract_feasibly(accepted_state, step);
        auto actual_step = difference(trial, accepted_state);
        double predicted = quadratic_decrease(lin, actual_step);
        auto value = gpu.evaluate_objective(problem, trial);
        if (value.domain_ok && predicted > 0 && value.cost < lin.cost
            && gain_ratio(value, lin, predicted) > acceptance_ratio) {
            accepted_state = trial;
            update_damping_after_acceptance();
            publish_iteration_metrics();
            break;
        }
        increase_damping();
        if (pause_or_numerical_failure()) return stopped_status(accepted_state);
    }
}
```

- **Nielsen 阻尼更新**：当真实代价下降且增益比 $\rho > \eta$ 时接受候选，$\lambda \leftarrow \lambda \cdot \max(1/3, 1 - (2\rho - 1)^3)$，$\nu \leftarrow 2$；拒绝时保持同一线性化，令 $\lambda \leftarrow \lambda \cdot \nu$、$\nu \leftarrow 2\nu$，并按新 $\lambda$ 重新执行局部消元与线性求解。
- **收敛与停止分类**：仅在已接受状态重新线性化后，原目标在活动物理约束切锥上的投影梯度无穷范数与 KKT 残差满足容差时，报告数值收敛（自由坐标梯度可先作快速非收敛下界筛查）。控制器分别报告：梯度收敛、梯度与步长/代价同时收敛、浮点停滞、代价进展停滞（非收敛）及调用者安全停止。

## 8. GPU 数据布局、精度与 cuDSS 边界

- **常驻 SoA 与 `FactorPlan`**：设备端常驻整数 `PTS`、镜头/实体索引、源 `UV`、有限支持域及噪声相关组；`FactorPlan` 在拓扑确定时预编译参数块偏移、局部连通组与上三角 CSR 目标槽位，正常迭代仅刷新数值，不回传完整 Jacobian。
- **同源模板与 FP64 精度**：CPU 与 CUDA 共用头文件中的几何与投影函数（辅以小维度前向自动微分），生产路径全程采用 `FP64`。启动时记录设备显存预算、观测数、活动列数、局部块最大维数、CSR 非零元数及 cuDSS 符号分析内存估计。
- **cuDSS 复用规则**：CSR 稀疏模式不变时仅在首轮执行 `analysis`，后续迭代复用符号分析并执行 `factorization` 与 `solve`；新增镜头、插入样条结点或变更活动参数列时重新执行 `analysis`，并检查分解返回码与线性残差 $\|S\,\Delta q - \mathrm{rhs}\|$。

## 9. Windows / RTX 5070 Ti 构建要求

构建说明见 [native/README.md](../native/README.md)。本机 RTX 5070 Ti 计算能力为 Blackwell `12.0`（`sm_120`），需使用支持该架构的 MSVC、CUDA 工具链及匹配的 Windows cuDSS 库（运行期加载 `bin` 下 DLL，链接期使用 `lib`）编译并验证实际核函数加载。

<a id="run-contract"></a>
## 10. 运行、暂停、恢复与产物记录

- **直接消费当前输入**：启动求解或续算直接读取已准备好的当前数据与参数状态（人体拟合绑定见 [连续人体与鞋刀拟合模块](../calibration/program_tracking/body_tracking/README.md)），仅校验当前输入与模型的必要一致性，不重放历史数据生成链。
- **日志与状态隔离**：运行日志记录目标分项、参数块规模、设备分段耗时、域拒绝原因、阻尼 $\lambda$、接受/拒绝状态及产物路径。失败候选步绝不覆盖已接受状态；优化器数值输出与人工视觉验收状态分开存储。
- **安全停止与续算**：支持在 GPU 操作安全边界响应 `request_stop()` 或回调停止信号，在同一进程 handle 内保留接受状态与阻尼继续求解（跨进程完整优化器磁盘 checkpoint 恢复见 [REBUILD.md](REBUILD.md#能力概览) 待完成项）。结果审阅与交付遵循 [VALIDATION.md](VALIDATION.md#工程验证与交付)。

## 11. 参考资料与代码入口

- **外部技术参考**：[Ceres CUDA/cuDSS 文档](https://ceres-solver.readthedocs.io/latest/installation.html) · [cuDSS 官方指南](https://docs.nvidia.com/cuda/cudss/latest/index.html) · [Blackwell 兼容性指南](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/) · [Madsen–Nielsen–Tingleff LM 讲义](https://www2.imm.dtu.dk/pubdb/edoc/imm3215.pdf)
- **仓库核心入口**：[core_api.h](../native/include/rinkspace/core_api.h) · [gpu.py](../src/rinkspace/core/gpu.py) · [gpu_geometry.py](../src/rinkspace/session/gpu_geometry.py) · [geometry_relations_current.json](../events/ankara_2026/model_constraints/geometry_relations_current.json)
