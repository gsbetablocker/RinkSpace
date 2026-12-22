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
| [review_delivery.py](calibration/program_tracking/body_tracking/review_delivery.py) | 节目人体回投视频分片合并、整片编码校验与过期审阅产物回收 |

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
