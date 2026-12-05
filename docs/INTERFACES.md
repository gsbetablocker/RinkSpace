# 实现接口：现有入口与目标合同

本页说明 `rinkspace` 已实现的 CLI、Python 与原生 C ABI 接口，以及待落地的聚合求解合同。数值模型见 [SOLVER.md](SOLVER.md)，能力概览见 [REBUILD.md](REBUILD.md)。

## 1. 模型构建、导入与预览入口

在仓库根目录及对应 Python 环境中执行（未 editable 安装时设置 `PYTHONPATH=<项目根>/src`）：

```text
python scripts/build_core.py --out DIR [--cmake EXISTING_CMAKE] [--cuda] [--cudss DIR] [--generator Ninja]
python -m rinkspace model import-d78 --model FILE --relations FILE --out FILE
python -m rinkspace model preview --scene FILE --library DLL_OR_SO --out DIR
python -m rinkspace model import-state --model FILE [--complete-state FILE] --scope FILE --source-binding FILE [--shot ID] --library FILE --out DIR
python -m rinkspace model preview-curling --scene FILE --library FILE --out DIR
python -m rinkspace model preview-field --scene FILE --library FILE --out DIR
```

- **原生构建**：构建目录位于源码树外。CUDA 默认使用 `--cuda-architectures native`，`--cuda-fast-compile 0|min|mid|max` 控制编译优化档位（默认 `0`，禁用 fast-math），产物路径与能力标志写入 `build.json`（CPU 构建 `cuda_built=false`；CUDA + cuDSS 构建开启 `nonlinear_solver_implemented=true`）。
- **模型导入与预览**：`import-d78` 生成 `rinkspace.scene.seed.v1` 结构初值；`import-state` 校验 `--source-binding` 中的原视频、时基与观测清单后导入完整镜头状态供回放（传 `--unverified-replay` 仅生成未校验回放状态）。各 `preview*` 命令输出几何渲染与回执。
- **原生核心绑定**：Python 入口为 `rinkspace.core.native.NativeCore(library_path)`（见 [native.py](../src/rinkspace/core/native.py)），C ABI 定义在 [core_api.h](../native/include/rinkspace/core_api.h)。ABI 2 采用 `float64`、行优先连续内存与调用方分配输出缓冲；新增函数在调用前按符号检查可用性。
  - 静态相机数组 `camera[22] = R[9], C[3], fx, fy, cx, cy, skew, k1, k2, p1, p2, k3`；围挡参数 `board[6] = half_length, half_width, rx, ry, exponent, height`。
  - 时变相机通过 `project_motion` 调用完整 rig + 样条状态并求解隐式滚动快门行曝光唯一根（未认证返回状态码 `9`）；有效深度与光学域内的有限画外投影正常求值，批接口对非法点返回逐行状态码并将 `UV` 置为 `NaN`。
- **广告安装预览**：
  ```text
  python -m rinkspace model preview-print-installation --scene FILE --assets FILE --instance ID --camera FILE --source-video FILE --scope FILE --pts INT --library FILE --out DIR
  ```
  校验 `--assets` 与场景登记 SHA 一致，核对 `--scope` 中源视频 SHA、尺寸、时基与镜头范围，精确解码指定整数 `PTS` 原帧（保存 `decoded_source.png`），并通过共同 C++ `BoardCourse` 展开面映射输出 `unfolded.png / three_d.png / source.png / source_full.png / geometry.json / result.json`。安装块参数为 `[s_origin, z_origin, rotation, width, height]`。若仅用 `--frame FILE` 代替 `--source-video / --scope`，则标记 `native_source_verified=false`。
- **保存相机导入**：`compat.joint_camera.import_joint_camera` 按声明的 `control_coordinates` 块和偏移读取已保存的分镜头相机控制点；`domain.camera.complete_camera_rig` 打包完整 38 项或 43 项（含广角 Brown 扩展）rig 数组。

### 原片连续取点入口

```text
python -m rinkspace observe read --request FILE --out DIR
python -m rinkspace observe check-source --request FILE --out DIR
python -m rinkspace observe programme --job FILE --out DIR [--resume] [--previous-job FILE]
```

- `observe read` 调用 `SourceRinkReader`，按整数 `PTS` 序列从首帧已确认包出发，经双向光流传递结构身份、导航点与法向（切镜处重置记忆），再在当前帧 RGB 上读取材料边界（围挡正面读取蓝带上沿与黄带下沿，仅见顶面时读取朝冰边缘）。通过 `enable_candidate_admission: true` 显式开启候选准入。
- `observe check-source` 对照原片读数输出修复候选；`observe programme` 按节目任务清单组织多镜头读取与断点续读。

## 2. 节目范围与源时钟约定

节目范围读取所属 `rebuild_scope.json`（样本见 [冈田芽衣短节目](../events/ankara_2026/programmes/okada_mei_sp/README.md#源与范围)）。区间统一采用半开区间 `[first_pts, stop_pts_exclusive)`，曝光唯一键为 `(source_id, int64 pts)`；时间秒数由 `(pts - reference_pts) * time_base` 计算（JSON 中保存有理数分子与分母）。

`prepared` 与 `review` 均记录 `required_shot_ids`、`selected_shot_ids` 及各镜头处理区间：仅选子集时标 `scope_status="subset"`，完整覆盖全部必需曝光时标 `scope_status="complete"`，缺失镜头或曝光显式列出 ID 与范围。

## 3. 数据准备与审阅编排 CLI

- **广告模板导入与预览**：
  `model import-ad-assets --input FILE --out FILE`（调用 `compat.ad_assets.import_mixed_ad_template` / `append_source_atlas`）与 `model preview-ad-assets --assets FILE --library FILE --out DIR`，保留外轮廓、内孔与解析图形，拒绝覆盖已存在输出。
- **数据集准备与回放审阅**：
  ```text
  python -m rinkspace prepare --input FILE --scope FILE --shots all|s01,s04 --out DIR [--library FILE]
  python -m rinkspace review --prepared DIR --state FILE --assets FILE --shots all|s01 --library FILE --out DIR [--compare FILE]
  ```
  目标聚合求解 CLI（尚未实现）：
  ```text
  python -m rinkspace solve --prepared DIR --state FILE --options FILE --library FILE --out DIR
  python -m rinkspace resume --run DIR --library FILE
  ```

| 命令 | 状态 | 输入与输出 |
|---|---|---|
| `prepare` | 已实现 | 当前输入清单与 `scope` → 自包含 `prepared` 目录（校验数组 dtype/shape/SHA 与实体契约） |
| `review` | 已实现 | `prepared` 目录、参数状态、资产映射及可选 `--compare` 对照状态 → 同 `PTS` 的 `review.json`、静帧与整镜叠加视频 |
| `solve` | 待实现 | `prepared`、初值、`RunOptions`、CUDA+cuDSS 库 → 新运行目录 |
| `resume` | 待实现 | 原运行目录与最近完整磁盘 checkpoint → 追加日志并继续求解 |

对应的 Python 编排函数：
```python
session.prepare.prepare(input_path, scope_path, shot_ids, out_dir, *, core=None, local_charts=None) -> PreparedReceipt
review.render.render(prepared_dir, state_path, assets_path, shot_ids, library_path, out_dir, compare_path=None) -> ReviewReceipt
```
`domain.scene_assets.snapshot_scene` 与 `domain.runtime_rigs.snapshot_runtime` 分别快照场景/广告资产与机位/控制点数组，重写包内相对路径并绑定内容哈希以生成 `prepared` 的 `revision`。预览渲染优先读取系统字体或环境变量 `RINKSPACE_CJK_FONT` 指定的字体文件。辅助命令 `model rebuild-glyphs` 与 `domain.entity_graph.render_graph` 使用 `advanced` 依赖组（SciPy / Matplotlib）。

### 冰面线与围挡底边的固定交点

`Feature(kind="fixed_junction", surface="ice", measurement="material_point")` 可声明跨表面交点 `junction_relation="ice_board_bottom"`：两个父实体分别属于 `ice` 与 `board.bottom`，`branch="0"|"1"` 指定有向冰面直线与连续围挡的两个有序交点之一。

`domain.junctions.evaluate_ice_board_junction` 经原生 `rs_ice_board_junction` 检查连续围挡、有限冰面线支持域、指定分支及双方 `Z = 0`（拒绝顶边、延长线虚交点、相切或重合）。固定交点无逐帧 `station`，在观测数组中记为 `kind=0, local_index=-1, support=[0, 0]`。包含该类交点的 `prepare` 与 `load_prepared` 需传入支持该符号的 `NativeCore`。

### 广告内部几何的共同可调状态

- **整幅印刷版式与底板包含约束**：以 [print_layout_components.json](../events/ankara_2026/scene/print_layout_components.json) 为例，同一广告的文字、标志、内孔与解析图形共享正轴仿射变换（10 维 `print_shape` 存储中，非线性形变项默认置零冻结）。已确认彩色底板可声明 `PrintTemplate.material_domain = {kind: "physical_unit_panel", boundary_path_ids: [四边], evidence: {...}}`（对应原生 12 整数 `ScenePath` 的 `code=1`），GPU 求解器在步长可行性与候选验收中同步检查图案路径落于四边底板与围挡高度内。`print_square`（3 参数：中心 `UV` + log 边长/高比）与 `print_rectangle`（4 参数：中心 `UV` + log 宽高）由原生核直接构造正交矩形。
- **`ParameterState` 与局部切空间图（Local Charts）**：
  - `domain.parameters.compile_scene_parameters(scene, scene_path, *, local_charts=None, optimize_scene=False)` 生成不可变 `ParameterState`（统一 `float64` 存储向量、稳定 block ID/offset、活动局部列与冻结/规约列）。
  - `SceneParameterModel.evaluate_print(..., state=..., jacobian=True)` 返回展开面 `SZ`、世界 `XYZ`、完整存储导数 `jacobians_by_block` 以及经局部基底矩阵 `d_ambient_d_local`（`rinkspace.parameter_layout.v2`）映射后的紧凑活动导数 `active_jacobians_by_block`（末轴与 `parameter_columns[id]` 严格对应）。
  - `migrate_parameter_state(..., station_bindings=..., core=...)` 支持旧参数状态的矩匹配迁移及单调材料映射下的辅助 `station` 重编码。材料平面预览通过 `rs_sample_print_deformed_material_path` / `rs_sample_print_analytic_material_path` 求值。

## 4. 持久化输入与输出格式

所有持久化 JSON 采用 UTF-8（禁 `NaN/Infinity`），数值数组采用 C 连续小端 `.npy`（禁 `pickle`），相对路径限制在所属资产根目录内。

### 当前输入与 prepared

- `rinkspace.input.v1` 必填字段：`dataset_id, revision, scene_ref, rigs_ref, shots_ref, sources_ref, observations_ref, features_ref, noise_groups_ref, provenance_ref`。
- `rinkspace.prepared.v1` 的 `manifest.json` 包含上述身份、`parameter_layout_ref / initial_state_ref / parameter_dependencies_ref`、`scope_ref / required_shot_ids / selected_shot_ids`、各实体索引表、`arrays`（每项含 `path, dtype, shape, sha256`）与 `model_configuration`。最小观测数组布局（行数 `N`）：

| 数组名 | dtype / shape | 语义 |
|---|---|---|
| `uv` | `float64 [N, 2]` | 原始源像素坐标 |
| `pts` | `int64 [N]` | 原生整数曝光时间戳 |
| `source_index, shot_index, feature_index` | `int32 [N]` | 指向 manifest 中的稳定 ID 索引表 |
| `kind, active, split` | `uint8 [N]` | `kind`: `0`=固定点 / `1`=曲线；`active`: `0/1`；`split`: `0`=拟合 / `1`=选择 / `2`=检查 |
| `noise_group_index` | `int32 [N]` | `-1` 表示使用独立协方差，否则指向相关组索引 |
| `covariance` | `float64 [N, 3]` | 独立行的 `(xx, xy, yy)`；相关组行填零并由组白化矩阵 `W` 定义 |
| `support` | `float64 [N, 2]` | 有限曲线参数支持域；周期围挡与固定点填零占位 |
| `support_kind` | `uint8 [N]` | `0`=有限参数域；`1`=整圈连续围挡未缠绕弧长 `s`（native `kind=7`） |
| `local_index` | `int64 [N]` | 固定点为 `-1`；曲线点指向局部 `station` 索引（跨帧同材料点共享同一索引） |

- **测量语义与相关组校验**：`Feature` 校验冰面中线/轮廓定义（拒绝旧外/内边缘兼容别名）与广告 `PrintCurveBinding`（`instance_id::template_path_id`、`role`、`parent_contour_key`）。相关组保存 `int64[m]` 有序行索引、列序为 `u0, v0, u1, v1, ...` 的白化矩阵 `W`（`float64[r, 2m]`）及有效秩 `r`。`prepare` 与加载器共同校验 JSONL 元数据与数值数组逐行一致。

### 状态快照与审阅输出

- `rinkspace.state.v1`：`state_id, scene_revision, prepared_revision, layout_revision, parameter_blocks, values_ref, local_values_ref, shots, origin, user_approval`（可选附带 `station_bindings_ref`）。
- `review.json`：`state_id, prepared_revision, source_ids, required_shot_ids, selected_shot_ids, scope_status, covered_pts, missing_pts, entity_inventory, missing_entities, artifacts, comparison, user_approval`。

### 驻留 GPU 评估、线性化与连续 LM〔已实现〕

- **构建驻留问题**：`NativeSceneGPU(scene_path, core).resident(*, camera, controls, path_ids, stations, pts, observed, scene_directions=None, scene_lower=None, scene_upper=None, scene_charts=None, motion_times=None, rigs=None, camera_ids=None)` 返回 `ResidentResidualProblem`（支持 `evaluate("cpu"|"cuda")` 与 `close()`）。
- **相机与场景参数接入**：
  - `configure_scene_parameters(...)` 接入共同几何、尺寸、安装与印刷版式方向（受限冰面支持 `rs_gpu_ice_actual_chart_version()=1` 消去 6 个冗余名义见证方向）。
  - `configure_camera_parameters(...)` 接入每机位 27 维基础流形或 31 维广角 Brown 扩展流形（双轴云台定义摇摄轴端点 `P = rig[15:18]`、有符号轴间距 `a = rig[21]`、俯仰轴端点 `Q = P + a*h`、光心 `C = Q + R^T(d + e_z * pupil(z))`）；支持 `active_names_per_rig`、`camera_coupling.v1`、局部嵌套样条加密 `local_motion_refinement`、曝光端点三次延拓 `continue_exposure_halos` 以及运动学极值包络 `configure_camera_envelope`（含跨镜头焦段入瞳检查 `joined_zoom_domain=True`）。
- **线性化与剖面查询**：
  - `configure_pixel_linearization(...)` / `rs_g2_attach_pixels`：原始像素残差平方和。
  - `configure_linearization(...)` / `rs_g2_attach`：相关组 `W` 白化与组级 Huber。
  - `configure_profiles(..., mode="exact")`：有理三次图像查询曲线与投影曲线交点隐式求导（可选 `feasibility_restoration` 仅用于域恢复）。
  - `linearize("cpu"|"cuda")` 装配局部连通块与保留上三角 CSR（64 位值偏移、32 位行列索引），诊断导出使用 `export_blocks()` / `export_sparse_blocks()` / `probe_rows()`。
- **联合约束步与连续求解器**：
  - `configure_solver(lower=..., upper=..., device_budget_bytes=..., host_budget_bytes=..., ...)` / `rs_g3_attach` 配置边界、阻尼度量（默认 `D=I`，可选 `jacobi*`）与显存预算；独立像素模式可选开启 `profile_trial_stations=True`。
  - `solve(gradient_tolerance=1e-7, step_tolerance=1e-6, relative_cost_tolerance=1e-10, ...)` / `rs_g4_solve` 在 C++ 内连续执行阻尼消元、cuSOLVER 局部块分解 + cuDSS 主系统求解、联合 Schur 可行步回缩与 Nielsen 阻尼更新。
  - 支持 `request_stop()` 安全中断与同 handle 续算、`refine_curve_stations(mode="global"|"local")`、`export_state(trial=False|True)`、`stationarity_diagnostics(include_constraints=True)` 及 `performance_metrics()`。

## 5. 目标聚合生命周期与运行契约〔待实现蓝图〕

统一数据集 `solve / resume` 计划采用以下 C++ 聚合接口与磁盘契约：

```cpp
CompiledProblem compile_problem(const PreparedProblemView&, const ActiveSet&, const BackendOptions&);
RunResult solve(CompiledProblem&, State&, RunState&, const RunOptions&, RunControl&);
ProjectionBatch project(const CompiledModel&, const State&, ArrayView<ProjectionRequest>, ProjectionWorkspace&);
Checkpoint snapshot(const CompiledProblem&, const State&, const RunState&);
void request_stop(RunControl&);
```

- **运行目录结构**：输出 `run.json`（绑定 `rinkspace.run_options.v1`）、`main.log`、`events.jsonl`（事件类型 `started / phase / iteration / checkpoint / stopped / error`）、`result.json` 与原子替换的 `checkpoints/<sequence>/`（包含完整接受状态、局部 `station`、LM `lambda/nu` 与布局版本，支持跨进程严格 `resume`）。
- **进程退出码规划**：`0`=正常完成，`2`=参数或契约错误，`3`=能力或依赖缺失，`4`=数值或资源失败，`5`=预算耗尽，`130`=收到停止信号并安全保存快照。
