# RinkSpace 文档导航

| 要完成的事 | 从哪里开始 |
|---|---|
| 查看进展与复算包 | [项目进展](../ROADMAP.md) · [版本记录](../CHANGELOG.md) · [验证发布包](RELEASING.md) |
| 重算一套短节目 | [轻量下载和复算](REPRODUCE.md) → [安卡拉节目索引](../events/ankara_2026/README.md) → [原片与数值来源](GITHUB_REVIEW.md) |
| 读懂报告 | [坐标、时钟与模块](ARCHITECTURE.md) → [实际实现范围](REBUILD.md) → [验证与误差](VALIDATION.md) |
| 处理新节目 | [建场与观测准入](rink_model/BUILD_SPEC.md) → [分镜与相机](PTZ_RECONSTRUCTION.md) → [批量自动重建和验收](PTZ_AUTOMATION.md) |
| 处理人体和鞋刀 | [连续轨迹与联合拟合](../calibration/program_tracking/body_tracking/README.md) → [三维回放](RESULTS_3D_PLAYER_ZH.md) |
| 构建与开发 | [环境分层](../environments/README.md) · [原生核心](../native/README.md) · [求解器](SOLVER.md) · [接口](INTERFACES.md) · [维护](../MAINTENANCE.md) |
| 核查资产 | [分项许可](../LICENSE.md) · [许可核查](LICENSING_REVIEW.md) · [第三方来源](THIRD_PARTY_ASSETS.md) |

## 相机专题

PTZ 指水平转动、俯仰与变焦。首次重建请从上表开始。下面按画面问题查找具体方法，专题试验中的参数和结果属于各自记录的版本。

| 现象或任务 | 参考 |
|---|---|
| 定位全片回投偏差 | [逐曝光审阅](PTZ_AUDIT.md) · [观测复读与验收](PTZ_QUALITY.md) · [材料冲突与整镜筛查](PTZ_GUARD.md) · [独立检验工具](../tools/ptz_verifier/README_zh.md) |
| 圆弧、靶圈与蓝区读边 | [成对取边](PTZ_REVISION.md) · [中圈历史读数](PTZ_ARC_REVIEW.md) · [圆弧轮廓](PTZ_CONTOURS.md) |
| 冰面线段不连续或交点偏移 | [线段追踪](PTZ_SEGMENTS.md) · [断续直线](PTZ_CONTINUITY.md) · [交点双边复核](PTZ_JUNCTIONS.md) · [冰道长边](PTZ_LANES.md) |
| 跨镜或跨节目偏差 | [材料身份](PTZ_IDENTITY.md) · [同位置跨节目复核](PTZ_CROSSVIEW.md) · [同帧材料偏移](PTZ_OFFSETS.md) · [读边与初值](PTZ_EVIDENCE.md) |
| 镜头运动、尺度和景深 | [竖边方向](PTZ_DIRECTION.md) · [相机高度与深度](PTZ_DEPTH.md) · [同镜平摇与变焦](PTZ_SWEEP.md) · [地面运动](PTZ_GROUND_MOTION.md) · [入瞳与畸变](PTZ_OPTICS.md) |
| 回查试验与失败记录 | [共同几何候选对照](PTZ_EXPERIMENT.md) · [赛事复核日志](../events/ankara_2026/RESEARCH_LOG.md) · [冻结失败快照](GITHUB_REVIEW.md#冻结九镜头失败快照) |

## 时间、范围与版本

- **SP / FS** 分别指短节目和自由滑。一次独立原片曝光以视频身份和整数 PTS 定位，时间用有理时基换算。报告曲线的显示采样率可低于原片曝光率。
- **冻结场地** 表示后续拟合沿用已选定的场地模型。当前指定版用于后续比较，精度状态单独登记。用名义尺寸换算出的米制量仍受尺度假设约束。
- **实测、传播、推断** 分别说明原片直接读点、沿画面关联传递和依靠模型补足。复核时应保留三者的区别及缺失区间。
- **发布与继续工作** 分别使用 [公开结果清单](../events/ankara_2026/public_results.json)与[本机工作索引](../events/ankara_2026/body_fit_continuation.json)。工作索引可能包含还在检查中的新版本。
