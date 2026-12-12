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
| [coupled_local_refiner.py](coupled_local_refiner.py) | 局部 C2 端点锁定 B 样条窗口精修求解器，窗口外轨迹逐比特保持不变 |

## 2. 回放导出与成片核验

- **3D 播放器与原片回投导出**：
  - [coupled_span_review.py](coupled_span_review.py)：耦合求解结果的同源 `1080p50` 整鞋 OpenGL 深度遮挡回投渲染与独立 3D 播放器资产导出。
  - [programme_world_player.py](programme_world_player.py) · [programme_motion_overlay.py](programme_motion_overlay.py)：`ProgrammeMotion` 的同源 3D 播放器资产与原片叠加回投导出。
  - [mounted_replay.py](mounted_replay.py) · [body_review_overlay.py](body_review_overlay.py)：`MountedProgrammeMotion` 的同源 3D 播放器资产与 OpenGL 深度遮挡原片回投导出。
  - [deliver_native_body_review.py](../../../events/ankara_2026/tools/deliver_native_body_review.py) · [check_body_review_video.py](../../../events/ankara_2026/tools/check_body_review_video.py)：安卡拉赛事同源时钟视频核验与播放器交付入口。
- **分片合并与存储回收**（[review_delivery.py](review_delivery.py)）：核对原片曝光序列与参数哈希，交付同源 3D 回放与单画幅回投视频，并回收临时审阅产物。
