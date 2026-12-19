# 版本记录

软件版本取自 [rinkspace.__version__](src/rinkspace/__init__.py)。数据按赛事、节目和参数 SHA-256 登记。同一软件版本可以对应多个数据提交。

## 未发布

- 增加[按节目打包和逐文件验证](docs/RELEASING.md)。每个 ZIP 固定一个 Git 提交、CPU 环境锁、场地、相机、运动参数、动作标注和外部人体模型身份。
- 新增[五套节目的复算参考](events/ankara_2026/report_reference.json)。核对原片时钟和状态后，分别检查平均滑行速度、峰值速度和有效滑行距离。
- 将运动学报告中的旋转姿态分析、精修器中的观测解析和滑行窗口选择拆为独立模块。原调用入口继续可用。观测和窗口测试可在 CPU 环境运行。
- 场地、尺度和回放可以显式指定[赛事配置](docs/ARCHITECTURE.md#event-profile)。保留原有历史登记和工作启动方式。

## 2026-12-19 · [63233ca9](https://github.com/gsbetablocker/RinkSpace/commit/63233ca9395826982899230e26b61448b2279a46) · 软件 0.4.0

- 五套短节目可从公开轨迹重算。金书贤采用 1219 版，修订 S07 连跳 3T 的落冰和滑出。冈田芽衣、Chen Xi Jin、Nayeon Ko 和 Stefania GLADKI 使用 1217b。
- 增加跨节目错配检查、轻量检出说明和 [Windows、Ubuntu 复算检查](https://github.com/gsbetablocker/RinkSpace/actions/runs/50484029112)。
- 已验证登记参数到报告的计算路径。原片重拟合、独立尺度和接冰精度的核验状态见[验证说明](docs/VALIDATION.md)。

本节记录 Git 提交。引用方式和可复算包的验收条件见[发布说明](docs/RELEASING.md)。
