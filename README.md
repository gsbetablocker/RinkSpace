# RinkSpace

从花样滑冰转播中重建冰场、相机与选手的三维运动。把不同镜头放回同一个冰场，用原片的整数时间戳（PTS）对齐身体、冰鞋和刀刃。

RinkSpace reconstructs rink geometry, camera motion and 3D skater trajectories from figure skating broadcasts. [Reproduce a report on CPU](docs/REPRODUCE.md) · [Project website](https://rinksciencelab.org)

[![冈田芽衣短节目，左图为估计质心在冰面的投影，右图为同一时段的速度。相同颜色表示相同时间段，虚线表示下半身推断。](docs/okada_sp.svg)](docs/REPRODUCE.md)

**安卡拉 2026 · 冈田芽衣短节目**　图中 0 秒对应原片 00:22.120。左右两图按时间着色，虚线为下半身推断段。图取自 [1217b 登记](events/ankara_2026/programmes/okada_mei_sp/body_provisional_final_1217b.json) 的报告采样。绝对尺度、人体空间位置及冰刀接触仍待独立核验。

[五套可复算的短节目与数据版本](events/ankara_2026/README.md) · [复算这张图的数据](docs/REPRODUCE.md) · [方法与验证](docs/README.md) · [如何反馈问题](CONTRIBUTING.md)

## 快速试用

**从参数生成一份真实节目的报告。** 在新的 Python 3.11 环境、仓库根目录下运行。只需 CPU 和公开的参数文件，无需原片、人体模板或 GPU。还没下载仓库时，先用[轻量克隆](docs/REPRODUCE.md#small-checkout)按需取文件。

~~~console
python -m pip install -e ".[reports]"
python -m rinkspace programme-analytics --public-index events/ankara_2026/public_results.json --programme-id okada_mei_sp --output-dir ../okada-report
~~~

用浏览器打开 `../okada-report/report.html` 查看轨迹、速度和动作分段。`analysis_report.json` 的 `provenance` 应显示 8,329 个曝光、原片 PTS 283136–2415104、时基 1/12800 和参数摘要 `25c5cd00ff7c`。

**只检查安装。** 合成示例运行几何、速度、曲率与拼接测试，不需要下载赛事数据。

~~~console
python -m pip install -e ".[dev]"
python -m rinkspace doctor
python -m rinkspace demo --out ../rinkspace-demo
python -m pytest tests/test_geometry.py tests/test_motion.py tests/test_mosaic.py tests/test_demo.py -q
~~~

打开 `../rinkspace-demo/index.html`。`summary.json` 中的速度约 2.80 m/s，半径约 8.00 m。

## 继续探索

| 目标 | 入口 |
|---|---|
| 核对 5 套短节目的 42,164 个曝光 | [节目目录](events/ankara_2026/README.md) · [原片来源和历史复核](docs/GITHUB_REVIEW.md) |
| 从原片拟合、检查相机或本地回放 | [分层环境](environments/README.md) · [相机重建](docs/PTZ_RECONSTRUCTION.md) · [三维播放器](docs/RESULTS_3D_PLAYER_ZH.md) |
| 了解误差和证据范围 | [实现状态](docs/REBUILD.md) · [验证标准](docs/VALIDATION.md) · [独立 PTZ 检验](tools/ptz_verifier/README_zh.md) |
| 追踪版本与复算包 | [项目进展](ROADMAP.md) · [版本记录](CHANGELOG.md) · [打包与验收](docs/RELEASING.md) |
| 开发、审阅和复用 | [架构与专题索引](docs/README.md) · [维护入口](MAINTENANCE.md) · [运动预测实验归档](events/ankara_2026/MOTION_JEPA_1219.md) |

`rebuild` 是当前默认开发分支，`main` 保留早期实现。引用结果时请附提交、节目 ID 和参数 SHA-256。报告从已登记的轨迹计算指标。从原片重新拟合还需相应素材、机位确认和外部模型。

## 许可

项目自有内容和第三方资产分别适用[现有许可声明](LICENSE.md)与[分项说明](docs/LICENSING_REVIEW.md)。比赛视频、截图和叠加画面不随仓库分发。部分历史参数及模型使用 Git LFS。
