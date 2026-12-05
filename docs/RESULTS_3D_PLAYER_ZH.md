# RinkSpace 三维结果播放器

本地三维播放器（基于 AITViewer / Pyglet）按配置加载连续人体蒙皮、骨架、双鞋刀实体与共同冰场几何，按原片整数 `PTS` 同步回放与多版本对比。

## 1. 启动入口

各节目最新登记版本统一记录在 [body_fit_continuation.json](../events/ankara_2026/body_fit_continuation.json) 中，可直接双击对应节目目录下的 `START_LATEST_3D.cmd`（例如 [冈田芽衣 3D 回放](../events/ankara_2026/programmes/okada_mei_sp/START_LATEST_3D.cmd)）。

局部窗口对照入口：

| 局部对照窗口 | 启动脚本 | 原片时间范围 |
|---|---|---|
| S01 全身与鞋刀 | [START_3D_COMPARISON.cmd](../launchers/START_3D_COMPARISON.cmd) | 22.120–44.960 秒 |
| S05 源结构窗口 | [START_3D_SEQUENCE_BLADE.cmd](../launchers/START_3D_SEQUENCE_BLADE.cmd) | 76.000–95.000 秒 |
| S05 软支撑窗口 | [START_3D_SOURCE_FUSION_SUPPORT.cmd](../launchers/START_3D_SOURCE_FUSION_SUPPORT.cmd) | 76.000–95.000 秒 |

通用启动脚本 [START_3D_RESULTS.ps1](../launchers/START_3D_RESULTS.ps1) 支持 `-Config` 指定配置文件、`-Variant` 选择候选版本、`-Fresh` 从片段起点打开。

<a id="historical-player-entries"></a>
### 历史对照入口

- **1106 / 1107 全节目早期版本**：[START_3D_PROGRAMME_TRAJECTORY.cmd](../launchers/START_3D_PROGRAMME_TRAJECTORY.cmd)，配置见 [programme_trajectory_1106.json](../events/ankara_2026/programmes/okada_mei_sp/programme_trajectory_1106.json)、[viewer3d_programme_trajectory_1107.json](../events/ankara_2026/programmes/okada_mei_sp/viewer3d_programme_trajectory_1107.json)、[viewer3d_programme_action_1107.json](../events/ankara_2026/programmes/okada_mei_sp/viewer3d_programme_action_1107.json)。
- **足鞋穿戴与片段检查**：[START_BOOT_INSPECTION.cmd](../launchers/START_BOOT_INSPECTION.cmd) · [START_3D_INTEGRATION.cmd](../launchers/START_3D_INTEGRATION.cmd) · [历史候选索引](../events/ankara_2026/programmes/okada_mei_sp/README.md#历史人体候选导航)。

## 2. 交互操作

| 功能 | 快捷键或界面控件 |
|---|---|
| 播放／暂停 | `Space` 或左侧播放按钮 |
| 前后逐帧步进 | `,` / `.` 或上一帧／下一帧按钮 |
| 定位指定曝光 | 拖动帧号滑条或输入片段内帧序号 |
| 旋转、平移与缩放视角 | 左键拖动旋转、右键拖动平移、滚轮缩放（暂停时均可操作） |
| 切换标准视图 | 侧视 `XZ`、侧视 `YZ`、俯视、全冰场按钮（切全冰场自动关闭跟随） |
| 锁定／找回运动员 | “自由／回到人体”按钮或 `X`（跟随模式仅平移观察相机，保持观察角度与距离） |
| 透视内部与冰面以下 | 调节人体／冰面／鞋壳透明度，切换剖面与显示层开关 |
| 慢速回放与多版本对比 | `0.25x` / `0.5x` 慢放；结果下拉框切换保存版本（保持当前源 `PTS` 与观察视角） |

## 3. 图层含义与尺度绑定

- 播放器在同一曝光中点时刻展开保存的人体与双鞋刀三维网格；橙色与青色用于区分模型双脚图层，粉色 `P` 为骨盆中心，黄色 `G` 为骨盆向 `Z = 0` 冰面的竖直投影（全片新配置支持直接显示并跟随 24 质量段合成质心 `com_world_mid`）。
- 场景单位与米制的条件换算随各版本配置保存（例如早期 S01 配置 [viewer3d_s01.json](../events/ankara_2026/programmes/okada_mei_sp/viewer3d_s01.json) 为 `60.001045` 米/单位，[viewer3d_fullbody_1102.json](../events/ankara_2026/programmes/okada_mei_sp/viewer3d_fullbody_1102.json) 为 `59.961697` 米/单位；当前全节目配置按所属候选登记读取）。

## 4. 环境安装与配置自检

Windows x64（Python 3.11）在配置好外部数据盘（见 [MAINTENANCE.md](../MAINTENANCE.md#配置外部输入与输出)）并准备 SMPL-X 模型后，运行 [install_viewer3d.ps1](../environments/install_viewer3d.ps1) 安装播放器环境（许可说明见 [LICENSING_REVIEW.md](LICENSING_REVIEW.md#viewer3d)）。

可在仓库根目录执行以下命令启动或校验配置文件完整性：

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\launchers\START_3D_INTEGRATION.ps1 -Clip jump -Variant A_root -Fresh
powershell -NoProfile -ExecutionPolicy Bypass -File .\launchers\START_3D_INTEGRATION.ps1 -Check
powershell -NoProfile -ExecutionPolicy Bypass -File .\launchers\START_3D_SUPPORT.ps1 -Check
powershell -NoProfile -ExecutionPolicy Bypass -File .\launchers\START_3D_SPIN_MODELS.ps1 -Check
~~~
