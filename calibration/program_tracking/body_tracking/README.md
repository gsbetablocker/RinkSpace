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

### 分层曝光相机与不同步的动作时钟

逐曝光相机提供 `ExposureCamera` 时，用 `motion_axis()` 排序动作时刻，按 `row_to_state` 给每个原片曝光层回投。保留原生整数 PTS、重复帧、叠化权重和相对机位延迟。不同步机位的相邻动作时刻可能倒序或相隔多个周期。

1. `exposure_body_fit.world_fit` 处理初值与全身。随后用 `exposed_lower_mask` 的鞋部提示、分割精炼和下缘观测，以及 `programme_partial_boot`、`programme_source_steel` 的钢刃读点。包靴裤袜遮住的区域采用单向覆盖，检测不到的部位保留失效原因。钢刃点存踝坐标系材料位置和传感器像素法向，法向约束无法识别沿刀身的平移。
2. 在 `coupled_local_refiner.ExposureLocalRefiner` 构造时传入相机、现有动作包、姿态层、鞋部方向观测和钢片读点。按原求解器的 `run_local()` 执行两阶段优化，再用 `export_samples()` 写入髋、膝、踝。与原路径共用层级 FK、刚体装配、遮挡模式、李群样条和控制量优化。采用逐层 q16 投影和分数时刻接冰项，未启用旧相机的分行读出项。调用 `evaluate_material` 在相同方向与相同读点上比较前后版本。
3. 用 `feasible_lower_body` 检查连续骨轴和实体鞋刀，`constrain_leg_changes` 限制同一鞋被左右腿重复检测造成的突跳，保留手已经固定的抓足链。用 `seat_support` 检查膝盖伸直后 IK 端点的可达范围。若更新了支撑段节点，重新求帧间支撑曲线。核对实体触冰、刀弧横滑、每个材料点的速度、抓足距离和同源投影。相片误差和三维干涉分别汇报。
4. 三维回放使用 `python -m rinkspace.viewer3d.layered <节目动作登记.json>` 生成原生 `ResultsPlayer` 的资源。节目目录下的 `START_LATEST_3D.cmd` 读赛事索引，`-Motion` 选择动作轴。用 `-Check` 和 `-Motion -Check` 分别核验。观测层有人工身份修正时用登记中的评分包核对实际回投和显示点序。

### 阶段 A · 独立二维人体与鞋刀跟踪

[`exposure_image_tracks`](exposure_image_tracks.py) 用原片曝光、二维检测、弱掩膜和原画读点重新定位人体与双鞋。读取冻结相机的时轴和来源指纹，不读取三维轨迹。识别以运动员自身左右为准，坐标为原片像素，刀段按尾端到前端排列。

```text
python -B -m calibration.program_tracking.body_tracking.exposure_image_tracks STAGE CAMERA OBS OUT --review REVIEW [选项]
```

`CAMERA` 指向冻结相机登记，`OBS` 包含 `pose_v1.npz`、`flip.npz` 和训练时所需的 `boot/masks/`。`OUT` 为数据盘观测目录，`REVIEW` 为数据盘验收目录。已有登记时优先直接读取 `tracks.npz`。重新训练或导出试验使用独立目标目录，以免覆盖已登记的文件。

1. 新建观测时，先准备原画刀轴 `reads.csv`。可用 `centers.csv` 登记搜索位置和遮挡，`qualification.csv` 标记复核结果，`joints.csv` 登记关节读数。原片帧与 PTS 必须一致。先用 `detect --model ONNX` 取得四路新候选，随后执行 `patches → train → scan → negatives → train → scan`，加入误检背景再扫描。模型推理与训练使用现有 CUDA 环境。
2. 依次执行 `detail → adaptive → measure → flow → extent → track`。有动作区间时为 `detail` 和 `track` 传相同的 `--events FILE`。姿态、掩膜、局部刀段与双向光流分别保留。两次相邻曝光属于不同镜头或动作轴不连续时断开时序关联。
3. `audit` 导出逐脚观测、中断、接回、时钟映射与统计。`film --name STEM --audio MEDIA` 生成原片时钟和运动时钟多轨回放。用 `verify --name STEM` 解码检查时间戳、画面和声音。本回放使用 1920×1080 原画。

`tracks.npz` 中 `body` 为 COCO 17 点，`joint` 保存读点来源。`center`、`counts` 和 `outline` 表示鞋中心与有效轮廓，轮廓按曝光和左右脚顺序连续存放。`blade` 为两个可见端点，状态枚举随包保存为 `joint_codes`、`boot_codes` 和 `steel_codes`。缺测坐标留空。传播值与图像读点分开，`role_hint` 只表示动作区间或复核给出的脚别提示。实线仅说明二维画面有可用刀段，实体触冰仍需三维检查。

### 阶段 A2 · 按原画动作复核二维鞋刀

沿用上面的入口，使用另一个 `OUT` 和 `REVIEW` 目录。依次运行 `material`、`motion`，每次加 `--baseline BASE --events FILE --motion-plan PLAN`。BASE 为 A 的观测目录，包含原始局部灰度、响应图、轮廓和轨迹。FILE 是同一批经原画复核的动作记录，PLAN 由节目登记，绑定原片、相机、动作文件与 A 的指纹。重跑 `motion` 会同时导出常规审计和动作审计。沿用 `film` 和 `verify` 生成与逐轨解码检查。

[`exposure_skate_motion`](exposure_skate_motion.py) 检查刀刃两侧和两端的图像响应。器材反光和压缩模糊可能产生多条相似边缘，竞争严重时降低可信度。PLAN 以闭区间登记动作与支撑提示，`-` 沿用已有提示，`?` 表示本段换脚待定。膝、手和冰刀接触分别处理。交叉步根据同侧膝踝和遮挡两侧的轨迹维持脚别，长弧线可用冻结相机和冰面局部切线。双足滑行中仍分别估计两脚。快速转向、点冰、腾空、切镜和接触改变时限制或中断传播。旋转时仅在同镜头、同抓刀状态内比较跨圈局部纹理。

读取 `tracks.npz` 时保留以下区分。

- `steel` 与 `blade` 保存图像分级和候选。`motion_blade` 为复核时展示的线段，`motion_origin` 对应 `origin_codes`。仅 `direct` 是检测或复核通过的图像线段。`weak_image` 仍有疑问，其余非空来源均为传播或推断。`motion_ordered` 为假时不能给端点定头尾。`merged` 表示双鞋重合，原始候选不作独立脚别依据。
- `motion_center` 包含短时鞋中心估计，`center_origin` 非零时属于推断。`support_point` 仅提供位置，`point_radius` 是像素尺度的搜索范围，`read_radius` 非零时有原画读点。部分视角可以定位接近冰面的区域，仍缺少方向。`arc_proxy` 为二维切线参考，未参与人体三维求解。
- `role_hint` 为逐脚软提示，1 表示可能支撑，0 表示预计离冰，−1 表示待定。A2 的 `layout.npz` 和 `evidence.npz` 复用 A 原始输入，校正后的接触提示以 A2 的 `tracks.npz` 为准。具体复核记录保存在 `motion_plan` 和节目 PLAN 中。
- `motion.csv` 导出逐曝光逐脚动作、来源、原因和 A 原候选的图像剖面。`gaps.csv` 汇总缺少刀段和定位点的连续区间。`motion.json` 的帧间比较固定使用 A 的同一组光流参照，数值表示一致性。前后帧若同步跟到刀架上，仍须以原画纠正。

### 沿刀身失跟和抓刀复核

在同一曝光上保留原片行号、整数 PTS、运动状态和脚别。`programme_source_steel.section_basis` 用安装后的钢刀建立取样坐标。`match_boot_sections` 比较相近视角的整鞋、前段、后段和鞋筒。`score_boot_sections` 分开给出沿刃平移权重 `wt` 和横截面钢刃权重 `wy`。零权重表示该方向缺少可信证据。`plate` 标出疑似鞋底或刀架的强边缘。先对照前后原画，再用相同读点比较版本间的改进或回退。刀身缩成短线、鞋体重叠或出现反光时保留未采用的读数。

`programme_joint_support.solve_support` 可按脚启用控制点。双鞋交叉时可以用 `depth_precision` 约束沿视线的地面分量，遮挡时用 `shin_precision` 约束鞋内胫骨朝向。已有抓刀解配合 `wrist_targets` 约束可达范围，使用 `carry_grasp` 在原有接触曲线上保持手相对鞋刀的位置和朝向，必要时通过 `elbow_curve` 调节肘部的摆动平面。曲线横轴用运动纳秒，角度用弧度。重放阶段 `reacquire_support` 依次恢复腿部、更正量、站立曲线、滚动接触和抓刀。验收时分别检查手指与钢刃、骨轴与鞋壳、实体鞋底与冰面，并累积同一材料点在相邻采样间的横移绝对值。

### 按动作分段试算

`exposure_action_trial` 读取节目目录的试算配置、冻结相机、父版三维解、材料点和逐曝光跟踪结果。每段首尾以原片帧号和整数 PTS 双重登记。相同时刻的不同机位共用运动状态，保留各自的读点。按动作和支撑脚设置权重，弧线约束在切镜、快速转向和换脚时分开处理。遮挡段的离冰高度与交接时刻必须作为推断单独记录。此入口处理非腾空段。

调用 `python -m calibration.program_tracking.body_tracking.exposure_action_trial <配置路径> <阶段>`。先用 `fit` 求解，`--iterations` 可以指定迭代次数。用 `replay --recipe <复核参数路径>` 从求解增量重放支撑、鞋距、手刀接触和区间曲线。未编辑区间保留父版的加密接触节点。随后执行 `assess`、`compare`、`sweep` 和 `film`，最后一步使用支持 NVENC 的视频环境。试算和复核目录由配置指定，同名输出会更新。

`comparison.json` 对比同一批直接刀段和人体点。`foot_check.csv` 保留原始来源、采纳方式、刀端顺序、三维离冰高度和到下一时刻的横移。浮脚的横移包含动作本身，横滑统计只用连续近冰区间。注册三维预览时向 `rinkspace.viewer3d.layered.publish` 传入 `register=False`，将返回的条目写入独立的播放器索引。
