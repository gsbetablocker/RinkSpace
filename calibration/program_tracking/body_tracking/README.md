# 连续人体与鞋刀拟合模块

本目录实现花样滑冰节目在冻结共同冰场与分镜相机下的**连续三维人体（SMPL-X）与刚性双鞋刀（SkateBinding）状态表示、连续求解与同源回放交付**。物理验收判据见 [VALIDATION.md](../../../docs/VALIDATION.md#physical-skate)。

## 1. 核心状态与几何链路

| 模块 | 职责 |
|---|---|
| [absolute_motion_state.py](absolute_motion_state.py) | 在原片连续时间轴上参数化并求值世界米制骨盆平移与全身 55 关节旋转（含手指） |
| [skate_binding.py](skate_binding.py) | 按选手本人尺寸与左右安装参数（各 6 自由度 + 鞋形 5 对数参数），将鞋帮、鞋底、前后刀架、钢刃与刀齿刚性绑定到同侧三轴踝关节（每鞋登记鞋口、鞋尖、鞋跟、刀尾、刀中、刀齿 6 个材料节点及双刀缘网格） |
| [continuous_skate_mount.py](continuous_skate_mount.py) | 在标定所得 `csk_mount` / `csk_anchor` 基础上承载全身动作修订层 `csk_whole_body_*` |
| [programme_world_motion.py](programme_world_motion.py) | `1130` 世界系连续人体与鞋刀轨迹（`ProgrammeMotion`）求值器 |
| [mounted_programme_motion.py](mounted_programme_motion.py) | 刚性安装连续人体与双鞋刀轨迹（`MountedProgrammeMotion`）求值器，统一输出任意时刻人体蒙皮、双鞋刀实体与 24 质量段合成质心 |
| [registered_motion.py](registered_motion.py) | 统一加载并按原片秒数查询已登记的 `ProgrammeMotion` 与 `MountedProgrammeMotion` 连续状态 |
| [trajectory_backend.py](trajectory_backend.py) | 全节目轨迹数值后端（支持 CPU 导数装配、可选 `--gpu-linear` cuDSS 稀疏求解，以及单窗口 `--backend hybrid` GPU 兼容性扰动） |
| [exposed_lower_mask.py](exposed_lower_mask.py) | 在原片逐帧提取整鞋可见下段轮廓掩码 `exposed_lower`（适配半包袜套与裸靴） |
| [coupled_seed_inputs.py](coupled_seed_inputs.py) | 从单节目分镜 SMPL-X 种子拟合构建身高受约束的 `v4` 初始状态输入 |
| [coupled_bundle_builder.py](coupled_bundle_builder.py) | 汇集标定相机、2D 人体/足部关键点、`exposed_lower` 轮廓与事件观测，生成零留出原生 `PTS` 耦合求解输入包 |
| [coupled_body_skate_fit.py](coupled_body_skate_fit.py) | 零硬编码连续时间人体（SMPL-X）与双刚体整鞋（含双刀缘与刀齿支点）耦合 B 样条求解器（`v4_general_adaptive`） |
| [refinement_inputs.py](refinement_inputs.py) | 按原生 PTS 读取观测、应用明确的排除记录并选择滑行窗口。沿用原有观测格式的时基检查，可在 CPU 上单独测试 |
| [coupled_local_refiner.py](coupled_local_refiner.py) | 局部 C2 端点锁定 B 样条窗口精修求解器，窗口外轨迹逐比特保持不变 |

## 2. 回放导出与成片核验

- **3D 播放器与原片回投导出**：
  - [coupled_span_review.py](coupled_span_review.py)：耦合求解结果的同源 `1080p50` 整鞋 OpenGL 深度遮挡回投渲染与独立 3D 播放器资产导出。
  - [programme_world_player.py](programme_world_player.py) · [programme_motion_overlay.py](programme_motion_overlay.py)：`ProgrammeMotion` 的同源 3D 播放器资产与原片叠加回投导出。
  - [mounted_replay.py](mounted_replay.py) · [body_review_overlay.py](body_review_overlay.py)：`MountedProgrammeMotion` 的同源 3D 播放器资产与 OpenGL 深度遮挡原片回投导出。
  - [deliver_native_body_review.py](../../../events/ankara_2026/tools/deliver_native_body_review.py) · [check_body_review_video.py](../../../events/ankara_2026/tools/check_body_review_video.py)：安卡拉赛事同源时钟视频核验与播放器交付入口。
- **分片合并与存储回收**（[review_delivery.py](review_delivery.py)）：核对原片曝光序列与参数哈希，交付同源 3D 回放与单画幅回投视频，并回收临时审阅产物。

## 3. 冻结相机后的轨迹试算

1. 用 `rinkspace.frozen_ptz_programme.v1` 绑定相机快照、场地和片源。逐镜读取 `live`、控制点起点、间隔与曝光时间。核对 `rebuild_scope.json` 中的机位和原片整数 PTS。
2. 按原片重做人体初解。同一运动员可在 `stature_prior.shape_reference` 指定已有文件的相对路径 `path` 与 `sha256`，只沿用经身高核对的形状。画面出现多人时，`exposed_lower_mask --subject-dir` 可沿用人体识别的逐帧框。它核对片源、时基和 PTS 后重新识别腿脚、提取可见轮廓。
3. 用 `coupled_bundle_builder` 生成 `inputs/bundle.npz`。转体要区分转动时间和支撑脚时段，后者从原片判读后登记在 `spin_holds`。先跑一次不带扰动的 `coupled_body_skate_fit`，把全局解作为诊断起点。结合原片检查跨步前后腿顺序、同一只鞋的连续性、自由腿高度和腾空依据。按本节目观测用 `coupled_local_refiner` 做局部重拟合。
   用 `programme_trajectory_impact bind` 从关节回放重建鞋刀缓存，保存初始闭合差。`clearance` 检查原帧与帧间四等分采样的刚体间隙，失败会保留检查结果并以非零状态退出。冻结试算导出前，`coupled_span_review` 核对本次动作文件的检查结果。碰撞已排除时仍需从原片检查左右身份，尤其要防止两条腿在不穿模的情况下跟错侧别。
4. [programme_trajectory_impact.py](programme_trajectory_impact.py) 的各阶段均需传入 `--registration` 和 `--run`。`profiles` 按 `impact/spec.json` 生成两份像面偏移。在独立输出目录分别用 `coupled_body_skate_fit --projection-test` 加载 `impact/short.npz`、`impact/long.npz`，输出到 `impact/short`、`impact/long`。原始观测、相机参数与两次对照的初始条件保持一致。带 `diagnostic_only` 的结果禁止用作基线。
5. `compare` 输出 `impact/metrics.json`、`cuts.csv`、`impact.csv` 和逐帧 `measures.npz`。分别报告固定高度单点反推和全身重拟合的位移，连同未施加偏移区域的变化。背景残差只用于设定对照幅度。鞋刀可见性、模型支撑概率和刀刃最低点高度须分开解读。
6. 在 `clearance` 后运行 `materials`，对两鞋相交的时刻分别重验硬质部件和两把钢刀。再在 `compare` 后运行 `ankles`，按脚踝相对高度筛出三个版本都没还原的抬腿动作。它同时保留原始检测、融合后读数及鞋部轮廓间距，后两项可能共用腿部提示。


## 4. 整片精修与回放核对

- 在本节目事件文件中启用 `temporal_leg_identity`，可在构建观测包时根据连续曝光中的膝、踝和鞋尖运动推断左右关联。切镜和原片跳帧处断开像面路径。保留原始检测与关联版本，用原片正反向检查交叉步、旋转和起落跳。静止段可在 `standing_ranges_s` 中指定，画外段独立登记在 `lower_body_crop`。
- 全局拟合后，用局部求解器处理错跟、腿长和鞋刀闭合。在已核验的动作段内可用 `programme_clearance.refine_projected_chains` 和 `fit_observed_arm` 对齐肢端。跌倒、手扶冰和跪滑需分别检查髋、手和膝接触，刀刃最低点本身无法判断这些动作的支撑部位。
- 导出前对闭合动作运行 `python -m calibration.program_tracking.body_tracking.programme_clearance <motion.npz> --workers 7 --subdivisions 200 --also-slerp --output <run>/impact/clearance.json`。50 Hz 下以 0.1 ms 间距核查原生曲线和线性位移配合四元数球面插值的回放，检查骨轴相交、骨轴与实体鞋刀相交、双鞋相交及低于冰面 3 mm 的点。检查文件和播放参数通过 SHA-256 绑定。
- 在 `coupled_span_review` 生成播放器时可用 `--events <events.json>` 传递本节目片源、时基匹配的动作书签。跳跃按原片起落区间，旋转按范围换算到原生曝光。共享场地的其他节目的动作书签不参与导出。用 `--native-video-only` 生成同源回投，再用视频实际解码所得的每个 PTS 核对源时钟。
