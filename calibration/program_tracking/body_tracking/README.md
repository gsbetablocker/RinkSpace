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

## 2. 回放导出与成片核验

- **3D 播放器与原片回投导出**：
  - [programme_world_player.py](programme_world_player.py) · [programme_motion_overlay.py](programme_motion_overlay.py)：`ProgrammeMotion` 的同源 3D 播放器资产与原片叠加回投导出。
  - [mounted_replay.py](mounted_replay.py) · [body_review_overlay.py](body_review_overlay.py)：`MountedProgrammeMotion` 的同源 3D 播放器资产与 OpenGL 深度遮挡原片回投导出。
  - [deliver_native_body_review.py](../../../events/ankara_2026/tools/deliver_native_body_review.py) · [check_body_review_video.py](../../../events/ankara_2026/tools/check_body_review_video.py)：安卡拉赛事同源时钟视频核验与播放器交付入口。
- **分片合并与存储回收**（[review_delivery.py](review_delivery.py)）：核对原片曝光序列与参数哈希，交付同源 3D 回放与单画幅回投视频，并回收临时审阅产物。
