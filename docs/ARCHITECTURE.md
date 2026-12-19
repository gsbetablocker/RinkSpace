# 架构与模块职责

本文定义 RinkSpace 的模块职责、依赖方向与核心数据边界。已实现能力见 [REBUILD.md](REBUILD.md)，调用签名与数据格式见 [INTERFACES.md](INTERFACES.md)，数值方案见 [SOLVER.md](SOLVER.md)。

RinkSpace 输入带原生整数 `PTS` 的比赛原片、场景实体定义及像素观测，输出共同冰场几何、分镜头时变相机、同源回投审阅以及连续三维人体与鞋刀轨迹。赛事、节目与镜头均作为数据实例传入，公共代码不以赛事或选手名称作分支判断。

## 从登记到可读报告

[命令行](../src/rinkspace/cli.py)读取指定的[公开清单](../events/ankara_2026/public_results.json)。[公开参数读取](../src/rinkspace/public_results.py)以赛事目录为根，核对参数、相机、来源、动作标注和原生时钟。[单节目分析](../src/rinkspace/programme_analytics.py)计算指标，[报告渲染](../src/rinkspace/programme_report_html.py)从同一份数值生成离线 HTML。公开路径不依赖本机工作目录。

从原片重新拟合时，先确认来源与分镜，绑定同赛事的场地和机位，生成逐曝光观测与相机，再拟合人体与鞋刀。数值状态、工作版、原片回投和最终验收分别登记。[复算步骤](REPRODUCE.md) · [专题导航](README.md)

[旋转姿态分析](../src/rinkspace/programme_spin.py)只依赖 NumPy 和 SciPy。[局部精修输入](../calibration/program_tracking/body_tracking/refinement_inputs.py)独立读取原片 PTS 和观测，选择滑行窗口。[精修器](../calibration/program_tracking/body_tracking/coupled_local_refiner.py)保留原导入名和求解逻辑。

<a id="event-profile"></a>
## 赛事配置与历史兼容

[赛事配置读取器](../src/rinkspace/event_profile.py)从 `events/<event_id>/profile.json` 加载绑定。配置中的 `event_id` 要与目录名一致。新赛事沿用通用曲线测量规则，路径相对本赛事目录。以下字段按所需功能填写。

~~~json
{
  "schema": "rinkspace.event-profile.v1",
  "event_id": "second_rink",
  "metric_scale": "model_constraints/scale.json",
  "viewer_config": "programmes/sample/view.json"
}
~~~

- 场地导入时，把同一份 `profile` 传给 `curling_preview.import_current` 和 `field_model.build_model`。显式指定赛事时会检查上游几何身份和测量策略。
- `AssumedMetricScale.load(profile=profile, scene_path=scene)` 校验尺度来源与场景摘要，保持均匀尺度换算。比例和参考尺寸由本场登记给出。
- 播放器和缓存准备入口可传 `--event-profile`，也可单独用旧的 `--config`。新节目优先用输入包的 `source_identity_field`，另表绑定通过同一节目目录内的 `viewer_identity` 明确指定。不同赛事不能共用缺省的身份警告表。
- 未指定赛事的旧调用沿用[历史入口](../configs/legacy_event.json)及其[登记配置](../events/ankara_2026/profile.json)。历史尺度文件依赖 `USER_DESIGN_ASSUMPTION.md` 原件，缺少该文件时仍会停止核验。五套 CPU 报告不读取这份历史依据。

[第二赛事隔离测试](../tests/test_event_profile.py)使用临时生成的场地、原片时钟和播放器数据。该测试不启动三维窗口。

## 程序边界

系统由 `rinkspace` Python 包、CLI、人体与鞋刀拟合层以及经 C ABI 调用的原生 C++17／CUDA 数学核心组成。Python 负责数据准备、进程编排与可视化；C++ 控制数值求解生命周期，CPU 与 CUDA 共享同一套几何、相机与残差定义。

| 模块 | 职责 |
|---|---|
| `src/rinkspace/cli.py` | CLI 参数与路径解析、调用应用服务层 |
| `src/rinkspace/domain/` | 源时钟、实体图、观测、场景、机位、镜头及 `ParameterState` 领域模型 |
| `src/rinkspace/media.py`、`storage.py` | 原片 `PTS` 索引、帧解码，以及仓库路径与外部数据盘（`AssetStore`）路径解析 |
| `src/rinkspace/core/native.py`、`core/gpu.py` | CPU／GPU 原生库的薄绑定与 C ABI 符号检查 |
| `src/rinkspace/session/` | 当前数据准备（`prepare`）、`NativeSceneGPU` 编译、原片结构导航与观测读取 |
| `src/rinkspace/review/`、`viewer3d/` | 同源几何回投渲染、同 `PTS` 对照、审阅产物回收与本地三维播放器 |
| `calibration/program_tracking/body_tracking/` | 连续 SMPL-X 人体与刚性 `SkateBinding` 双鞋刀联合拟合、动作精修与回放交付 |
| `src/rinkspace/compat/` | 历史静态状态、相机与广告资产的兼容读取与等价迁移 |
| `native/include/rinkspace/`、`native/src/` | 公共几何与相机数学头文件、C ABI 及 CPU／GPU 驻留数值引擎 |
| `native/src/core_gpu.cu`、`gpu_linearization.cuh`、`gpu_solver.cuh` | CUDA 前向与局部导数、逐点或相关目标累计、局部连通消元、cuDSS 求解与连续 LM |
| `events/<event_id>/` | 赛事实体、人工确认事实、机位安装时期、场景参数与各节目（`programmes/<programme_id>/`）绑定 |

依赖方向：`CLI → session / review / viewer3d / body_tracking → domain + core + media / storage`。原生核心 `native/` 不反向依赖 Python；审阅渲染与优化残差共用同一前向投影实现。

## 数据所有权

| 对象 | 归属与边界 |
|---|---|
| `Source` | 原片身份（SHA-256）、画面尺寸、有理 `time_base` 与整数 `PTS` 索引 |
| `Scene` | 同一赛事布置时期共享的冰面、围挡、广告实体、参数与坐标规约 |
| `Rig` | 物理机位及安装时期、安装支点／转轴／杆臂和镜头光学族 |
| `Shot` | 源视频区间、`Rig` 引用及单镜头连续运动样条（切镜处断开） |
| `Observation` | 原始源像素 `UV`、整数 `PTS`、实体关联、测量语义、质量与噪声相关组 |
| `Trajectory` | 连续人体与双鞋刀参数、参考系定义、尺度换算及缺失/推断标记 |

固定交点由父实体与指定分支 `branch` 直接求交生成，无逐帧自由 `station`；有限曲线样本的 `station` 约束在实体真实支持域内；跨帧跟踪的同一材料点共享同一个局部位置变量。观测准入规则见 [BUILD_SPEC.md](rink_model/BUILD_SPEC.md#observation-eligibility)。

## 当前输入、数值状态与迁移

- `PreparedDataset` 保存自包含的场景／相机定义、源索引、实体表、观测数组及相关组白化矩阵 `W`（精确 schema 见 [INTERFACES.md](INTERFACES.md#当前输入与-prepared)）。
- 数值候选状态与人工视觉验收状态分开保存；运行日志与续算规范见 [SOLVER.md](SOLVER.md#run-contract) 与 [VALIDATION.md](VALIDATION.md)。
- 历史模块与新架构职责的对应关系记录在 [MIGRATION.json](MIGRATION.json) 中，供维护旧接口消费者时查阅。
