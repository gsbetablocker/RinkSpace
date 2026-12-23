# RinkSpace 工作约定

项目概览见 [README.md](README.md)，本机环境、存储配置与常用入口见 [MAINTENANCE.md](MAINTENANCE.md)。

## 协作与控制原则
- **机位辨认**：对具体曝光的机位拿不准时，直接发帧号和未叠加标注的原画面，请用户辨认。
- **严格服从当次指令**：要求分析/方案时只输出分析/方案；要求实施时在授权范围内直接完成实现、修复与验证。不自设时间/步数预算，不把单次任务升为长期规则。
- **拒绝防御性废话**：用中文简明直接汇报结论、改动与真实残差。禁止堆砌“X 不等于 Y / 不构成认证”式的免责套话。
- **主干优先，禁止脚本泛滥**：复用并维护公共模块、环境与统一入口，禁止为绕开问题在 `events/.../tools/` 下无限新建一次性补丁脚本。

## 本机项目协作
- 项目所有者已把两仓的任务统一放在私有 Trello 看板 RinkSpace。本机绑定见外部数据根的 `workbench/trello.json`。接手时先读对应总卡和最新指示。按整项研究、单套节目或一次独立交付复用卡，项目管理本身也在板上。不要为片段、每次试验或每次对话开卡。
- 开始实做、出现实质变化、暂停或交接时，由助手**原地改写**原卡正文为「一屏现状板」（上限约 800 字）：只写当前状态/版本、仍影响后续的用户判断与失败根因、下一步、最新本地证据路径与回退点。**严禁用 `---` 在正文无限叠楼写流水账**，过时过程态直接删去；需留阶段里程碑时发简短评论（3–5 行），详细报告与数据一律留在本地。写前重读并合并他人新结论，同步更新过时标题；已完工基建卡及时归档。未接入看板的助手交回简短结论，由已接入的助手同步，不能声称已同步。
- 同一任务可以交给多个助手独立尝试。并行写代码前按[任务工作区](MAINTENANCE.md#task-workspace)分开源码、分支和输出，保留已能运行的路线。单线工作可沿用原入口。单次试验可无结论，未经授权不得切换节目登记或发布。
- 每轮修改收尾、换任务和交接前，由助手从主仓执行 `scripts/task_workspace.py check <编号>` 保存现场。原仓用 `checkpoint main` 或 `checkpoint website`。正式计算优先走 `run`，未自动识别的输入输出由助手声明。按[实验登记](MAINTENANCE.md#research-snapshots)查找、对照和隔离恢复。用户没有作出审阅判断时，保留待审状态。
- 节目库按赛事和节目独立管理。接手时从主仓查看 `python -m rinkspace programme-db status --event <赛事> --programme <节目>`。登记变化后由助手执行 `programme-db refresh`，按[节目库说明](MAINTENANCE.md#programme-db)更新 Trello 节目库总卡和相关节目原卡。未经明确指定，算法实验、候选、复核结果都不改变续算、冻结或发布版本。
- 更换网站节目版本前后，由助手按[发布说明](docs/RELEASING.md#web-release)保存旧版和候选，检查当前构建。经授权上线后核对公开资源，回填网站原卡。保留未复算和证据不全的状态。

## 代码、数据与存储红线
- **职责隔离**：公共数学与求解代码（`native/`、`src/rinkspace/`、`calibration/`）不得硬编码赛事或选手名称。赛事模型与事实归 `events/<event_id>/`，节目绑定归 `programmes/<programme_id>/`，不同赛事的场地、广告与相机参数分别核实。
- **双盘分工**：OneDrive 仓库仅放核心源码、环境清单、赛事定义与最终登记参数；GPU Python 环境、预训练权重、比赛原片及大型运行产物一律放 `D:\CodexData\RinkSpace_Data`（经 `configs/storage.json` / `AssetStore` 解析，复用既有目录）。
- **防膨胀存储红线**：禁止在节目目录长期落盘无压缩整片解码帧（`frames.npy`）或按试次堆积 `skin.npy`；取帧优先走 `rinkspace.frame_cache`（流式解码 / 无损切片 / 受管 `HotFrameCache`），烘焙皮肤优先走 `exposure_body_review.surface_hot_cache`（默认 2 槽 LRU）；同卷只读 `.npz` 复用一律走 `ptz_storage.link_or_copy`（禁止盲目 `shutil.copyfile`）；整场广播巡检优先 `broadcast-survey --thumbs-format jpeg`；多轨复核视频验收后清理单轨中间 `render.mp4`，定期执行 `python -m rinkspace storage gc --apply`。
- **路径长度限制**：在 OneDrive 内创建、复制或重命名文件前，核对完整绝对路径长度必须 `< 260`（UTF-16 代码单元），单文件名 `<= 255`。
- **Git 保护**：真实 Git 库位于 `D:\CodexData\RinkSpace_Data\.git`，仓库根 `.git` 仅为指针文件；严禁清理该目录、移回 OneDrive，未经明确要求严禁重写历史、`git commit` 或 `git push`。

## 建模、验证与交付约定
- **同源时钟与零留出还原**：严格使用原片整数 `PTS` 与原生时基。还原具体节目时，全片所有原始观测全部进入拟合（零留出），并在同一批原片上逐曝光及帧间时刻验收。
- **诚实证据**：保留原始读点、人工确认与失败记录，明确区分实测、传播与推断；模型软组织表面毫米级重叠留工程余量，刚体骨架与实体鞋刀严格核查三维几何与遮挡。
- **媒体与上下文卫生**：视频交付仅提供本地绝对路径与原片时间（供 PotPlayer 播放），不在对话中嵌入视频或自动拉起播放器；已审阅图片只保留结论与路径，不在后续轮次重复挂载大量历史图片。

## 模块参考索引（仅在修改对应子系统时按需查阅，勿无差别预读）

| 子系统领域 | 参考文档 |
|---|---|
| 场地、围挡、广告建模与观测准入 | [BUILD_SPEC.md](docs/rink_model/BUILD_SPEC.md) |
| 物理相机、滚动快门与 GPU 稀疏 LM 求解器 | [SOLVER.md](docs/SOLVER.md) · [INTERFACES.md](docs/INTERFACES.md) · [REBUILD.md](docs/REBUILD.md) |
| 连续人体与刚性鞋刀联合拟合 | [人体与鞋刀模块说明](calibration/program_tracking/body_tracking/README.md) |
| 画面审阅、物理接触与误差判定标准 | [VALIDATION.md](docs/VALIDATION.md) |
| 本机工具链、运行环境与存储路径 | [MAINTENANCE.md](MAINTENANCE.md) · [环境说明](environments/README.md) |
