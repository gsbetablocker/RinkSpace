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
2. 共享旧路径映射见 [storage.defaults.json](configs/storage.defaults.json) 与 [path_aliases.json](configs/path_aliases.json)；独立资源模板工具见 [PORTABLE_RESOURCES.md](docs/PORTABLE_RESOURCES.md)。
3. 本机 `D:\CodexData\RinkSpace_Data` 公共目录布局：
   - `runtime_tools/local_python`：基础 Python 环境（仓库 `.venv` 指向同一环境）
   - `runtime_tools/vision_cuda`、`runtime_tools/body_cuda`：视觉与人体 GPU Python 环境
   - `runtime_tools/body`、`cache/pretrained`：人体上游源码与通用预训练权重缓存
   - `runtime_tools/native_core`、`runtime_tools/cudss`、`runtime_tools/ceres`、`runtime_tools/program_tracking_native`：编译后的原生库与第三方运行库
   - `events/<event_id>/`：原片、预处理观测包、求解工作目录、3D 网格缓存与回投视频（历史归档索引见 `D:\CodexData\RinkSpace_Data\maintenance\historical_archive_notes.md`）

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
