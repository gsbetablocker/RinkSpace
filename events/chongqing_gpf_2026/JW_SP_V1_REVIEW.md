# 重庆青年组女单短节目 · 四套 v1 检查与续算记录

本轮已暂停，场地沿用重庆 v4。每套相机已在人体求解前单独冻结。人体和鞋刀保留为可继续修改的 v1 工作版。冈田的 v6 和刘的既有登记未改。

## 查看方法

[赛事目录](README.md)、节目登记和启动脚本在仓库中。`review/` 和 `body/` 开头的路径相对于数据盘 `events/chongqing_gpf_2026/programmes/<programme_id>/`，对应的影像、报告与工作参数保留在本机。

- 检查滑行动作时先用运动时钟的 CMD 或 25 Hz 视频。视频第二轨是同次曝光的原画。保留切镜处真实的运动时间间隔。运动版 CMD 在间隔中可显示连续模型的推断位置。
- 核对具体读点时用原片时钟。视频三轨依次为人体鞋刀、无标注原画、相机网格。带机位和误差面板的完整网格另列。音轨保持转播速度。
- 下列时间均从整场原片零点起算。每套视频从本段零点起播，逐帧换算见时钟表。

## 全套检查

|选手|原片画面|运动状态|冰标 / 蓝边中位误差 px|人体点中位 / P95 px|单刀横移 P95 mm|有效距离 m|
|---|---:|---:|---:|---:|---:|---:|
|Yihan WANG|5054|4208|0.41 / 0.24|3.70 / 23.03|0.92|515.6|
|Sumika KANAZAWA|4973|4142|0.40 / 0.23|4.15 / 22.78|2.00|527.0|
|Hana BATH|5100|4250|0.39 / 0.25|3.92 / 21.82|1.51|488.9|
|Sofiia DZEPKA|5124|4268|0.44 / 0.24|3.81 / 23.77|1.52|517.3|

人体误差按原片读点置信度大于 0.45、沿用修正后的关节归属统计。保留误检与遮挡造成的离群点。单刀横移以同镜头相邻 40 毫秒为单位，要求另一脚离冰超过 20 毫米、刀底贴近冰面、位移大于 40 毫米且转角小于 10°。有效距离按质心平滑轨迹排除旋转与原地段计算。

本轮完整解码 20 条人体回投视频轨，核对全部时间戳，另抽看 659 个原画叠加样本。8 个 CMD 均通过 -Check。按相邻运动状态间 400 等分抽查骨架与实体鞋刀，未检出刚体相交。手指与鞋刀的间隙来自抓持约束。所有动作来自同场单目视频，遮挡处保留模型推断。

## Yihan WANG　25:38.833–28:27.267

[运动时钟 CMD](programmes/wang_yihan_sp/START_MOTION_3D.cmd) · 25 Hz 回投（`review/body_v1/Wang_SP_Body_v1_25Hz.mp4`） · [原片时钟 CMD](programmes/wang_yihan_sp/START_LATEST_3D.cmd) · 原片回投（`review/body_v1/Wang_SP_Body_v1.mp4`） · 网格与机位（`review/grid_v1/Wang_SP_Grid_v1.mp4`）

节目报告（`body/trajectory_v1/body_v1_report.html`） · 时钟表（`review/body_v1/clock_map.csv`） · 逐曝光误差（`review/body_v1/exposure_checks.csv`） · 检查结果（`review/body_v1/qa.json`） · [节目登记](programmes/wang_yihan_sp/programme.json) · [相机锁定记录](programmes/wang_yihan_sp/frozen_camera_v1.json) · 复算步骤（`body/trajectory_v1/phrasing_recipe.json`）

26:11.167 高低机位切换的纵深由支撑刀和连续动作共同约束。高速横摇中 N4、N5 的广告边缘存在拖影。提刀后遮挡的手指、空中两脚的前后关系仍有推断。

符合单刀滑行筛选的 1711 个相邻曝光中，最大横移为 9.1 毫米，起点 25:56.800，右脚。抓持阶段模型最大间隙 0.40 毫米。皮肤表面局部重叠最大约 12.2 毫米。

续算读取 `body/trajectory_v1/body_v1.npz` 和 [本套原始观测与动作绑定](programmes/wang_yihan_sp/body_actions_v1.json)。人体参数 SHA-256 为 `ff69c44f5a9ccb5fd838961b4df2c8179638def5a28243a01d45bc58f2cad527`。

## Sumika KANAZAWA　31:51.667–34:37.400

[运动时钟 CMD](programmes/kanazawa_sumika_sp/START_MOTION_3D.cmd) · 25 Hz 回投（`review/body_v1/Kanazawa_SP_Body_v1_25Hz.mp4`） · [原片时钟 CMD](programmes/kanazawa_sumika_sp/START_LATEST_3D.cmd) · 原片回投（`review/body_v1/Kanazawa_SP_Body_v1.mp4`） · 网格与机位（`review/grid_v1/Kanazawa_SP_Grid_v1.mp4`）

节目报告（`body/trajectory_v1/body_v1_report.html`） · 时钟表（`review/body_v1/clock_map.csv`） · 逐曝光误差（`review/body_v1/exposure_checks.csv`） · 检查结果（`review/body_v1/qa.json`） · [节目登记](programmes/kanazawa_sumika_sp/programme.json) · [相机锁定记录](programmes/kanazawa_sumika_sp/frozen_camera_v1.json) · 复算步骤（`body/trajectory_v1/polish_recipe.json`）

32:28.167 两个低机位互切。刀底约 2 像素的差异沿视线可放大到约 0.6 米。33:08.7 胸前交叉的双腕有遮挡，34:26.233 提刀要留意左上臂。

符合单刀滑行筛选的 1427 个相邻曝光中，最大横移为 17.8 毫米，起点 34:06.967，左脚。抓持阶段模型最大间隙 0.33 毫米。皮肤表面局部重叠最大约 11.2 毫米。

续算读取 `body/trajectory_v1/body_v1.npz` 和 [本套原始观测与动作绑定](programmes/kanazawa_sumika_sp/body_actions_v1.json)。人体参数 SHA-256 为 `4fcfa998c4b9d7e42fcf1d94b9d8766f8a39f5dee312f0f83f0aeef253a9e697`。

## Hana BATH　44:15.500–47:05.467

[运动时钟 CMD](programmes/bath_hana_sp/START_MOTION_3D.cmd) · 25 Hz 回投（`review/body_v1/Bath_SP_Body_v1_25Hz.mp4`） · [原片时钟 CMD](programmes/bath_hana_sp/START_LATEST_3D.cmd) · 原片回投（`review/body_v1/Bath_SP_Body_v1.mp4`） · 网格与机位（`review/grid_v1/Bath_SP_Grid_v1.mp4`）

节目报告（`body/trajectory_v1/body_v1_report.html`） · 时钟表（`review/body_v1/clock_map.csv`） · 逐曝光误差（`review/body_v1/exposure_checks.csv`） · 检查结果（`review/body_v1/qa.json`） · [节目登记](programmes/bath_hana_sp/programme.json) · [相机锁定记录](programmes/bath_hana_sp/frozen_camera_v1.json) · 复算步骤（`body/trajectory_v1/polish_recipe.json`）

44:37.433 三周半落冰第一张有运动模糊，点齿到滚刃的时刻由前后曝光限定。45:21.300 附近按小跳处理。45:43.4 附近右手与右腿皮肤局部重叠。

符合单刀滑行筛选的 1301 个相邻曝光中，最大横移为 11.8 毫米，起点 45:58.267，左脚。抓持阶段模型最大间隙 0.81 毫米。皮肤表面局部重叠最大约 14.9 毫米。

续算读取 `body/trajectory_v1/body_v1.npz` 和 [本套原始观测与动作绑定](programmes/bath_hana_sp/body_actions_v1.json)。人体参数 SHA-256 为 `96856908f8ef502a106261b1eb11fa21259615fc0e22da5b48f57008f7238bfc`。

## Sofiia DZEPKA　50:26.400–53:17.167

[运动时钟 CMD](programmes/dzepka_sofiia_sp/START_MOTION_3D.cmd) · 25 Hz 回投（`review/body_v1/Dzepka_SP_Body_v1_25Hz.mp4`） · [原片时钟 CMD](programmes/dzepka_sofiia_sp/START_LATEST_3D.cmd) · 原片回投（`review/body_v1/Dzepka_SP_Body_v1.mp4`） · 网格与机位（`review/grid_v1/Dzepka_SP_Grid_v1.mp4`）

节目报告（`body/trajectory_v1/body_v1_report.html`） · 时钟表（`review/body_v1/clock_map.csv`） · 逐曝光误差（`review/body_v1/exposure_checks.csv`） · 检查结果（`review/body_v1/qa.json`） · [节目登记](programmes/dzepka_sofiia_sp/programme.json) · [相机锁定记录](programmes/dzepka_sofiia_sp/frozen_camera_v1.json) · 复算步骤（`body/trajectory_v1/phrasing_recipe.json`）

52:30.833–52:41.667 移动俯拍有 99 次曝光绝对参照不足，靠冰痕和前后镜头传递。52:50.167 脚踝读点离群，52:56.5 松手处手指路径含推断。

符合单刀滑行筛选的 1391 个相邻曝光中，最大横移为 13.0 毫米，起点 51:02.633，右脚。抓持阶段模型最大间隙 1.17 毫米。皮肤表面局部重叠最大约 12.9 毫米。

续算读取 `body/trajectory_v1/body_v1.npz` 和 [本套原始观测与动作绑定](programmes/dzepka_sofiia_sp/body_actions_v1.json)。人体参数 SHA-256 为 `3f1abc0263abf0ac8177b61c978cc7696895ca97369da16421459cfa3582023f`。
