# 开发与维护

项目基础安装与合成示例见 [README.md](README.md)，按功能分层准备环境见 [环境说明](environments/README.md)，原生 C++／CUDA 构建见 [原生核心](native/README.md)，工作约定见 [AGENTS.md](AGENTS.md)。

<a id="work-entry"></a>
## 常用工具与启动入口

| 工具或入口 | 用途 |
|---|---|
| [scripts/build_core.py](scripts/build_core.py) | 原生 CPU／CUDA／cuDSS 构建（`--check-toolchain` 可先探测本机编译环境） |
| [INSTALL_LOCAL.cmd](launchers/INSTALL_LOCAL.cmd) · [START_LOCAL.cmd](launchers/START_LOCAL.cmd) | 安装基础 `dev/acquisition` 依赖并启动本机 Web 工作台 |
| [START_POINT_EDITOR.cmd](launchers/START_POINT_EDITOR.cmd) · [参数说明](launchers/START_POINT_EDITOR.ps1) | 指定 Dataset、Media、SourceMedia、Model、Port 编辑带源身份的观测 |
| [RESULTS_3D_PLAYER_ZH.md](docs/RESULTS_3D_PLAYER_ZH.md) | 本地三维结果播放器（AITViewer）操作说明与入口 |
| [refresh_project_entry.py](scripts/refresh_project_entry.py) | 根据赛事与节目登记刷新本机结果面板 `D:\CodexData\RinkSpace_Data\workbench\START_HERE.html` |
| [task_workspace.py](scripts/task_workspace.py) | [并行任务与交接](#task-workspace)，两仓共用独立工作树、输出和本地检查入口 |
| [review_delivery.py](calibration/program_tracking/body_tracking/review_delivery.py) | 节目人体回投视频分片合并、整片编码校验与过期审阅产物回收 |

<a id="task-workspace"></a>
## 并行任务与交接

本机两仓用同一块私有 Trello 看板，地址只放在外部数据根的 `workbench/trello.json`。进度由执行任务的助手维护。开工先核对卡和本地证据，暂停时留下能接着做的一步。不要把试验清单或助手对话粘上看板。

| 每张卡的范围 | 交接时要保留的判断 |
|---|---|
| 一项研究 | 现有方法能做到哪、还解释不了什么。允许并行试错，分歧写明依据和能区分两种解释的检验。失败时保留最后一次可运行的版本 |
| 一场赛事的一套节目 | 区分当前续算入口、对照版本和候选。指出原片复核通过及仍存疑的部分。更新候选时保留原登记与用户判断 |
| 一项网站交付 | 分别说明本地预览、仓库提交和已核实的线上版本。目录、报告和回放先核对同一节目版本 |
| 一项管理改动 | 要解决的实际问题、已做过的验证和剩余限制 |

### 从主仓给一张卡开两个工作区

由助手从原始主仓调用。下例中的 `42` 是示意卡号，`a`、`b` 区分两条路线，`Abcd1234` 代表卡片 URL 中 `/c/` 后的短码。创建默认基于目标仓库当前 HEAD。仅在需要继承未提交改动时用 `--include` 指定已核对的、未暂存的修改或新文本文件。可一次列出多个路径，也可重复使用该参数。创建后核对实际导入清单。不会带入其余工作区修改。已有路线用 `check` 接手。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$task = 'scripts/task_workspace.py'
& $py -B $task create 42a --card Abcd1234
& $py -B $task create 42b --card Abcd1234
& $py -B $task materialize 42a events/ankara_2026/programmes/okada_mei_sp/action_evidence_1103.json
& $py -B $task check 42a
& $py -B $task run 42a -- python -B -m pytest -q -p no:cacheprovider tests/test_geometry.py
~~~

- 新研究工作区默认保留源码、文档、配置和共享资源索引，跳过 `events/` 和 `models/` 中其余数据。用 `create ... --with-path <仓内路径>` 或建好后用 `materialize <编号> <仓内路径>` 按需取当前任务版本的文件或目录。可一次写多个路径。优先指定文件，整套节目目录可能很大。仅在需要全量数据时用 `create ... --full`。网站和旧工作区沿用原有方式。
- 编辑已省略的文件前先用 `materialize`。它只补缺少的索引项，不覆盖已有修改。手动写回的省略路径在 `check` 和 `run` 时会重新纳入 Git 检查。通过 `run` 执行 pytest 时，自动清理本次的临时文件和缓存，保留显式输出。
- 把不同的 `w/<编号>` 目录分别交给写代码的会话。每份都有独立的索引和 `codex/task-<编号>` 分支。短目录用于兼容 Windows 长文件名。定位信息在 `workbench/tasks/<编号>/start.json`，有 `ready.json` 才表示创建成功。创建失败时保留现场，不自动覆盖同名目录或切到别人的分支。
- `run` 在对应工作树启动子进程。复用调用者的 Python 环境，优先加载该工作树源码。任务自己的 `data`、`out`、`tmp` 分别承接数据根、显式输出和临时文件。读取公共原片、权重时使用 `RINKSPACE_INPUT_ROOT` 下的原始绝对输入路径。写入使用任务的 `RINKSPACE_DATA_ROOT` 或 `RINKSPACE_TASK_OUT`。旧入口若写死绝对路径，先检查并指定任务输出，再运行。工作树不能阻止显式写入外部路径。
- 网站任务创建时增加 `--repo ..\rinkspace-web`。在需要本地预览时执行 `web-assets <编号>`，按该工作树目录取独立资源副本，再用 `run <编号> -- node scripts/check_site.mjs --local-data`。不会导入部署凭据。

<a id="research-snapshots"></a>
### 研发快照和实验登记

保存由执行助手负责。新任务用主仓的 `scripts/task_workspace.py`，旧分支也从这个入口启动。每轮修改收尾、换任务或交接前运行 `check <编号>`。直接在原仓工作时用 `checkpoint main` 或 `checkpoint website`。源码没变就复用上一次记录。没有常驻监听，编辑器里未写入磁盘的内容无法保存。

- `run` 在执行前固定工作树、输入和命令，退出时登记结果和退出状态。运行期间源码变化会另存结束版本。程序异常退出保留失败记录，强制断电后遗留的 `running` 需要核对进程。版本查询和帮助跳过登记。
- 本机已绑定工作台的主仓及带本版代码的任务树，直接执行 `python -m rinkspace programme-analytics`、`python -m rinkspace.programme_analytics` 或 `python -m calibration.program_tracking.body_tracking.exposure_ptz_pipeline` 也自动登记。通过 `run` 调用时只登记一次。其他克隆默认关闭，单次直调可设 `RINKSPACE_EXPERIMENTS=off`。
- 报告自动展开公开索引选中的节目，记录参数、标注、相机、原生 PTS 与时基。人体入口记录机位登记、原片、阶段、观测和续算目录。其他命令若依赖外部文件，由助手在编号前重复给出 `--input` 和 `--output`。只收集运行中新写或改写的输出。目录应限定到本次计算。
- 经 `run` 启动 `coupled_body_skate_fit` 或 `coupled_local_refiner` 时，登记相机、观测包、起始运动参数、指定批次及对应的观测文件。任务树按需从 `RINKSPACE_INPUT_ROOT` 读取共享 cuDSS 和人体模型。对照时按原片 PTS 核对局部窗口以外的轨迹。未登记的其他外部依赖仍用 `--input` 补充。
- `--purpose` 写研究问题，`--baseline` 指定对照编号。默认对照取同卡、同入口、同节目最近一次输入和源码稳定的成功运行。运行成功后保留待审状态，只有用户的明确判断才能登记通过或否决。审阅追加保存，保留之前意见。Trello 总卡只留有用的版本号和结论。

~~~powershell
$reportDir = Join-Path ((& $py -B $task check 42a | ConvertFrom-Json).output) 'turns'
& $py -B $task run --purpose '核对转体边界' 42a -- python -B -m rinkspace programme-analytics --public-index events/ankara_2026/public_results.json --programme-id jin_shuxian_sp --output-dir $reportDir
& $py -B $task history 42a
& $py -B $task history --review pending --programme jin_shuxian_sp
& $py -B $task show $id
& $py -B $task compare $previous $id
& $py -B $task verify $id --live
& $py -B $task restore $id
~~~

从 `history` 取编号。审阅用 `review <编号> accepted|rejected|uncertain|pending --note <依据>`。查找其他路线可用 `history --card <卡片短码>`。运行信息与证据只在数据根 `experiments/` 下保存。源码包含 Git 基线、实际代码、配置及未提交修改，删除项保留路径。按内容去重，跳过常见凭据文件、帧缓存和皮肤缓存。不要把密钥写进研究脚本、参数或备注。

`verify` 检查内容和外部引用，加 `--live` 还检查原输入是否已变。`restore` 每次新建隔离目录，恢复源码、归档输入和结果，并写出 `replay.json`，不会启动旧命令。原片、模型、原生库及超过 128 MiB 的文件仅按路径与 SHA-256 校验，缺失或改变时可用 `restore <编号> --source-only` 单独取回源码。复算前检查环境、登记文件内部的绝对路径、缺失输入、脱敏参数及输出位置。旧结果在 `results`，复算写入单独的 `out`。

<a id="programme-db"></a>
### 节目库与版本选择

节目按赛事 ID 和节目 ID 共同定位。助手从主仓查看节目库，结论写回 Trello「节目库」的原卡。算法任务的实验成功、人工审阅和节目版本指定各自独立。更换算法、生成报告或写出更新的运动包都不会移动节目入口。

~~~powershell
& $py -B -m rinkspace programme-db overview
& $py -B -m rinkspace programme-db status --event ankara_2026 --programme inga_gurgenidze_sp
& $py -B -m rinkspace programme-db check --event chongqing_gpf_2026
& $py -B -m rinkspace programme-db refresh
~~~

- `status` 每次现查分镜、相机、人体、动作标注、质量复核、报告和网站。指定一套节目会展开各版摘要、候选和历史登记。加 `--json` 查看证据路径、摘要和指定依据。`check` 发现冲突时返回 1。README 核对覆盖明确的当前版本声明和带摘要的复核标题，无法从任意叙述推断结论。
- `refresh` 从两仓与数据根重建 `workbench/programmes/status.json`。网站仓取自本机看板绑定，也可用 `--web` 指定。默认沿用上次线上核对时间。`refresh --online` 只读访问项目官网目录和数据域的清单、报告，逐份核对摘要。成功后更新 `online.json`。不下载整份线上回放。网站本地构建、网站仓 HEAD、已核实的线上记录及研究仓公开复算包分别列出。
- 工作版默认取节目登记或续算入口。对照版读取明确的基线参数。人体冻结版只认显式指定，暂定登记、相机冻结和精度验收分别记录。另存的复核结果、局部试算与尚未采用的后继版本保留在候选栏。历史登记在选用时重新验算参数。
- 用户明确选择版本后，助手用 `programme-db pin --event <赛事> --programme <节目> --role working|comparison|frozen --sha256 <至少12位摘要> --reason <依据>`。撤回用 `unpin` 并省略摘要。指定记录追加保存在数据根 `workbench/programmes/roles/`，只影响管理选择。原有运行入口、人体和相机登记、验收与线上发布保持原样。
- 节目登记或交付状态变化后，助手刷新并用 `overview` 核对 Trello 节目库总卡。卡上只保留规模、实际障碍和下一步。单次算法实验留在[实验记录](#research-snapshots)。

### 网站发布与复现

用 `python -m rinkspace web-release list --slug <网站节目名>` 查看历史版本、线上核对时间和已复算的提交。更换版本前后由助手按[发布说明](docs/RELEASING.md#web-release)归档，校验时同时核对报告、回放、相机和运动参数。结果写回网站原卡，档案留在数据盘。

### 主线集成

明确要求提交时，先运行 `check`。核对 `review_paths`（相对创建基线的全部路径，含新文件）、`changed_since_import`（继承后又改动的文件）和 `origin_changed`（原目录另有变化）。原目录或另一条路线也改了同一文件时，逐段比较后再集成。按任务选文件，单独验证，保留其他工作的暂存状态。卡片完成、发布登记及远端推送分别处理。脚本不会提交、合并、推送或清理分支。

## 配置外部输入与输出

需要比赛原片、预训练权重、GPU Python 环境或原生运行库的任务，通过以下方式绑定外部数据盘（本机配置为 `D:\CodexData\RinkSpace_Data`）：

1. 复制 [storage.example.json](configs/storage.example.json) 为 `configs/storage.json` 并设置 `data_root`（或设置环境变量 `RINKSPACE_DATA_ROOT`），也可向 `AssetStore(root, data_root=...)` 显式传入。
2. 共享旧路径映射见 [storage.defaults.json](configs/storage.defaults.json) 与 [path_aliases.json](configs/path_aliases.json)；历史资源模板与旧版工具见 [PORTABLE_RESOURCES.md](docs/PORTABLE_RESOURCES.md)。
3. 本机 `D:\CodexData\RinkSpace_Data` 公共目录布局：
   - `runtime_tools/local_python`：基础 Python 环境（仓库 `.venv` 指向同一环境）
   - `runtime_tools/vision_cuda`、`runtime_tools/body_cuda`：视觉与人体 GPU Python 环境
   - `runtime_tools/body`、`cache/pretrained`：人体上游源码与通用预训练权重缓存
   - `runtime_tools/native_core`、`runtime_tools/cudss`、`runtime_tools/ceres`、`runtime_tools/program_tracking_native`：编译后的原生库与第三方运行库
   - `events/<event_id>/`：原片、预处理观测包、求解工作目录、3D 网格缓存与回投视频（历史归档索引见 `D:\CodexData\RinkSpace_Data\maintenance\historical_archive_notes.md`）

## PTZ 复核目录的存储维护

从仓库根目录运行，`ptz-storage` 的范围是 `AssetStore.event / "qa"`。第一条查询只读，列出逻辑大小、估算占用、卷剩余空间、最大的十个子目录及可压缩总量。

~~~powershell
$env:PYTHONPATH='src;.'
.\.venv\Scripts\python.exe -B -m rinkspace ptz-storage
.\.venv\Scripts\python.exe -B -m rinkspace ptz-storage --compact --min-mib 0.125 --workers 3
.\.venv\Scripts\python.exe -B -m rinkspace ptz-storage --inherit
~~~

- `--compact` 在 NTFS 上原地压缩未压缩的 NPZ、NPY、CSV。默认阈值为 1 MiB。单个文件在同一个禁止其他写入的句柄内核对压缩前后 SHA-256，跳过多硬链接、已变化和正在写入的文件。跳过项会写入数据盘 `maintenance/ptz_storage/*.jsonl`。重跑可继续处理。原片、观测地址和文件摘要不随压缩改变。目录联接、符号链接和 Git 元数据不参与。
- `--inherit` 设置现有 QA 目录的 NTFS 压缩属性，随后直接在其中新建的文件和目录继承该属性。既有文件需另用 `--compact`。查看 Windows 属性时关注“占用空间”，逻辑大小包含解压后的完整字节。小文件按长度估算，刚写入的数据可能尚未刷盘。
- `ptz-experiment` 启停时报告输出目录及卷可用空间。可按次加 `--max-new-npz-gib N` 限制公共数组写入器发布的 NPZ 逻辑净增量。并发线程及拟合、重放子进程共享上限。超限保留上一版目标和此前已完成的文件，清掉该次临时文件。临时写入峰值、图表、CSV、视频以及其他进程单独占用空间。未指定时仅报告。
- 大型冰线试算可按[投影导数缓存维护](docs/PTZ_EXPERIMENT.md#ptz-cache)核验、回收和恢复。先确认目标实验已停止写入。带原始采样、未通过读数、人工复核、相机参数或重放的目录应按清单依赖保留。文件名、大小和日期都无法判定是否仍被使用。

## 全盘存储治理与安全回收

跨赛事数据盘的统一盘点、NTFS 透明压缩、节目 `.npz` 硬链接去重与可重建缓存回收入口为 `rinkspace storage`（`compact`、`dedup`、`gc` 默认 dry-run，显式传 `--apply` 才落盘，并向 `D:\CodexData\RinkSpace_Data\maintenance\storage\` 写入结构化回执）：

~~~powershell
$env:PYTHONPATH='src;.'
.\.venv\Scripts\python.exe -B -m rinkspace storage report
.\.venv\Scripts\python.exe -B -m rinkspace storage inherit --target events
.\.venv\Scripts\python.exe -B -m rinkspace storage compact --target events --min-age-hours 2 --apply
.\.venv\Scripts\python.exe -B -m rinkspace storage dedup --min-age-hours 2 --apply
.\.venv\Scripts\python.exe -B -m rinkspace storage gc --max-results3d-gib 12 --keep-skins 2 --apply
~~~

- `dedup` 严格限定在 `events/*/programmes/` 下对满足最小尺寸与修改间隔的 `.npz` 执行全量 SHA-256 校验后的同卷硬链接替换，**明确排除 `qa/` 目录**以维护导数缓存单链接约束。
- `gc` 安全回收：先执行未完成 3D 预览清理与各节目过期网格退休，再按 LRU 上限（默认 12 GiB）回收未固定/重复旧版本 `cache/results3d`（保留已登记、continuation 索引及正在打开的播放器租约）；清理已有同目录参数 `.npz` 对应的旧 `skin.npy`（保留最新 2 份及里程碑目录）；清理过期 `cache/decoded_frames` 与 `tmp/`、`cache/pytest_tmp/`、`*.partial`；可选 `--prune-crops` 在存在更新的 `camera_prior.npz` 时回收 `crops.npz`。
- 常用环境变量：`RINKSPACE_RESULTS3D_MAX_GIB`（`viewer3d/prepare.py` 烘焙后自动 LRU 软上限，默认 `16.0`，设 `0` 或 `RINKSPACE_RESULTS3D_AUTO_EVICT=0` 可关闭）、`RINKSPACE_REVIEW_CQ`（审阅视频 NVENC 默认 CQ，默认 `22`）、`RINKSPACE_REVIEW_CRF`（软件编码默认 CRF，默认 `21`）、`RINKSPACE_LOW_SPACE_GIB`（数据盘低空间告警阈值，默认 `80.0` GiB）。
- 整场广播巡检建议使用 `python -m rinkspace broadcast-survey <video> --out <dir> --thumbs-format jpeg`（与 `ThumbnailStore` 兼容，体积较 `thumbs.npy` 缩小约 30 倍）。当系统盘 `C:` 偏紧时，可在批处理任务中将 `TEMP`/`TMP` 临时指向 `D:\CodexData\RinkSpace_Data\tmp`，由 `storage gc --apply` 统一清理。

## 开发检查

~~~console
python -m rinkspace doctor
python -B scripts/check_onedrive_paths.py
python scripts/export_source_review.py --verify .
python -m pytest tests/test_geometry.py tests/test_motion.py tests/test_mosaic.py tests/test_demo.py -q
~~~

涉及公开资产范围核查时，可运行只读检查（报告输出至外部数据盘）：

~~~console
python -B scripts/check_github_readiness.py --data-root D:\CodexData\RinkSpace_Data --output D:\CodexData\RinkSpace_Data\diagnostics\github_readiness.json --review-only
~~~
