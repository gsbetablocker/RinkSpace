# 轻量运动网络的外部节目测试

2026-12-19 已归档。[结题记录](../events/ankara_2026/MOTION_JEPA_1219.md)汇总外测与后续复核。此阶段使用直接监督模型。

[前一轮五折实验](motion_jepa.md)比较了插值、直接监督和 JEPA。在这轮测试里，复用直接监督的三层 Transformer 及其解码器，在[网站发布清单](../events/ankara_2026/motion_jepa_1217.json)的全部节目上训练一份新权重。测试时冻结网络，不用测试节目选权重、调训练轮数或训练身份分类器。

[测试清单](../events/ankara_2026/motion_field_1218.json)给出每套待验收节目、对照旧版、原始观测、相机、检测缓存的摘要及已有原片复核区间。只按原片 SHA-256 排除训练与测试重叠，选手是否在训练中出现过另列。两个版本共享原片，不合并计算样本量。保留全部拟合观测，实验只读取现有结果，不修改网站、节目参数或回放。

## 在项目根目录复现

使用本机人体 CUDA 环境。为重新训练指定新的运行名。已有权重时可以从 evaluate 步骤重算。首次复查原片时先生成交叉裁幅，再估读踝点，最后看预测。以下命令直接复用[已记录的估读和不确定项](../events/ankara_2026/motion_field_anchors.json)。

~~~powershell
$env:PYTHONPATH = 'src;.'
$env:PYTHONIOENCODING = 'utf-8'
$config = Get-Content -LiteralPath configs/storage.json -Raw -Encoding UTF8 | ConvertFrom-Json
$python = Join-Path $config.data_root 'runtime_tools/body_cuda/Scripts/python.exe'
$cohort = 'events/ankara_2026/motion_jepa_1217.json'
$trials = 'events/ankara_2026/motion_field_1218.json'
$run = 'field_repeat'
& $python -B -m experiments.motion_field train --cohort $cohort --dist ../rinkspace-web/dist --run $run --epochs 50 --seed 17
& $python -B -m experiments.motion_field review --trials $trials --run $run
& $python -B -m experiments.motion_field review --trials $trials --run $run --low
& $python -B -m experiments.motion_field evaluate --trials $trials --run $run
& $python -B -m experiments.motion_field alerts --trials $trials --run $run
& $python -B -m experiments.motion_field_report --trials $trials --run $run
& $python -B -m unittest discover -s tests -p 'test_motion_[fj]*.py' -v
~~~

目录在 AssetStore 的赛事根目录下 `qa/motion_jepa/<run>/`，首次实测使用 `field_v1`。报告会核对模型与训练摘要、评估代码、原片读点和测试清单，并逐条复算原片估读误差和换脚数。重训若使被选中的提示帧变化，报告会因原片 PTS 不匹配停下，请另存新读点及清单，保留旧记录。

## 双踝交叠后重新分开

1. 载入 RTMW 关联缓存，将记录过左右互换的帧还原到互换前的踝点顺序。用本地每米像素值换算脚间画面距离。双踝原始分数均大于 3.5、在画内、距离大于 0.20 米等效投影时记为清晰。找连续 2 到 24 帧未达这一条件、最小间距低于 0.13 米等效投影的片段。要求片段及遮挡范围两侧各有连续两个清晰曝光，整个 100 帧窗口不跨镜头、无流丢帧标志和鞋出画标志。此处的距离仅用于图像筛选。
2. 缺口不超过 10 帧时遮双侧下肢 15 帧，超过时遮 30 帧。保留重现后的前两个曝光在遮挡内部，供打分。网络利用前后上下文、骨盆和上身，估计左右鞋刚体原点。与冰场坐标、随骨盆坐标的三次 Hermite 插值共用可见范围。追加测试固定在三维中对同侧鞋用 80% 原轨迹与 20% 预测做线性混合，三种方法权重相同。
3. 所有位置用同一相机逐行曝光模型回投。检测器对照取重现后两帧。原片抽查只取第一帧，在间距小于 0.08 米等效投影、至少 4 帧、交叉前后双踝处于髋部下方并且高度相近的候选中，每套按时间等距抽 6 段。AI 从无标注裁幅估读踝中心，保留裁幅原始坐标、原片坐标和读不清的空值。每帧对两种配对取较小的双踝平均欧氏距离，每段等权。看不清的仅排除原片读点分，不计零。
4. 这项试验测重现时能否接上脚位。现有轨迹的全片拟合已使用重现曝光，保留的上身和骨盆也可能带有拟合信息。检测器有误识别，完全遮住时没有独立三维参考。初筛发现高抬腿、裁幅外单靴等情况，另保存在 screening 中。

## 左右脚错跟

- 每 5 帧移动一次 100 帧窗口，以 30 帧遮挡区间的中间 5 帧评分。比较原左右分配与对调分配到预测三维位置的平均距离。仅在改进大于 0.10 米、预测和现有两组脚位间距都超过 0.15 米、连续至少 3 帧时模拟换脚。没有往测试轨迹注入人为错跟。
- 复核区间按历史原片记录核对脚序。自动扫描不读取区间来做决策。追加的已定位测试按区间居中放一个 30 帧缺口，分别统计按相同门槛交换和直接采用预测坐标的投影脚序。给定错误区间的成绩单列。脚序正确只说明左右投影次序相符，未验证深度、刀刃接触和关节约束。
- 全片检测器对照取双踝可见、分离超过 0.18 米等效投影的可评估帧。两种配对的平均像素距离差超过 0.08 米等效投影才判定支持某种顺序。交换前已有冲突减消除再加新增得到交换后冲突，不明确的另计。此阈值与历史复核报告中的筛查阈值不同。原片抽查优先取与现有顺序相反的提示段，每段选分歧最大的曝光，再按时间抽若干同意原顺序的提示段作为对照。
- `alerts.csv` 保留全部连续提示。在抽查帧中，`axis_margin_px` 是原轨迹左踝相对右踝在 AI 估读方向上的像素位移。正值支持保留，负值倾向交换。报告另以 15 像素区分弱证据，属于事后探索。按告警抽样的方向估计只供人工复核。

## 产物

| 文件 | 内容 |
|---|---|
| `report.html`、`metrics.json` | 可离线打开的分组对照、原片裁幅链接与统计摘要 |
| `direct.pt`、`training.json`、`frozen.json` | 网络与解码器参数、训练数据身份、训练日志和 SHA-256 |
| `field.json`、各节目 `trial.json` | 双版本身份、侧别冲突、已复核区间和旧版鞋踝分离检查 |
| `returns.csv`、`alerts.csv` | 双版本逐段误差和现版换脚提示。时间使用整数 PTS，原片秒数为 PTS 除以 12800 |
| 各节目 `motion_identity.npz`、`previous_identity.npz` | 两版本逐曝光的投影、网络预测位置、参与标记、交换建议和距离改善量 |
| 各节目 `cross.jpg`、`alert.jpg`、`source.jpg` 和同名 JSON | 原片交叉、换脚提示和初筛裁幅，以及每列原片时间。交叉读第四列，提示读第三列，行号从 1 开始 |
