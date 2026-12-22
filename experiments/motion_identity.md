# 左右脚错跟识别与复核

2026-12-19 已归档。连续追踪版初筛的六处疑点经逐帧复核均判为误报，详见[结题记录](../events/ankara_2026/MOTION_JEPA_1219.md)。初筛表及原始估读保留当时判断。

只读检查。读取原片、RTMW 图像检测、固定相机、三维鞋刀轨迹和支撑状态，输出报警、判据、原片时间与未叠加标记的裁幅。程序没有换脚、重拟合或写回节目文件的入口。

## 测试设计

沿用[四套节目的输入摘要](../events/ankara_2026/motion_field_1218.json)及[轻量预测实验](motion_field.md)训练的冻结网络。主测试中三个节目各用现版，指定的配对节目用旧版，再独立运行一次修订版。修订版只给相同原片时刻的负例对照，统计节目总数时只计一次。逐曝光使用整数 PTS，时基 1/12800 秒，步长 256。四套原片全程重新运行本机 YOLO11n-pose，裁剪范围参考不区分左右顺序的 RTMW 关键点。两者同看原片，错误可能相关。

[检测器](motion_identity.py)使用双刀缘网格最低高度和同侧支撑概率。每侧把单脚支撑与双脚支撑的概率相加。至少一侧低于 5 厘米且该侧支撑概率大于 0.40，才提供接冰证据。实际支撑仍可能有误。两种方法都不跨切镜、源流丢帧和靴子出画标记。成对踝点用同一逐行曝光相机回投，比较原配对与相反配对的两踝平均距离，分离太小、置信不足或两种配对都差时不投票。

- **初版**依据视觉分歧决定窗口中心，遮掉 30 帧下肢，比较冻结预测网络和随骨盆插值的轨迹。连续至少三个候选曝光，且动作预测与图像证据相互支持，或两个视觉模型至少五次同时在近冰面反对当前轨迹，才产生报警。中间最多连三帧，两个视觉模型都同意当前轨迹时断开。预测使用前后两侧的动作，属于离线检查。
- **连续追踪对照**在看到初版成绩后追加。复用观测构建器的 temporal_leg_identity，用 RTMW 的膝、踝、跟点相对运动与加速度检查跨帧关联。撤销关联缓存中的侧别重排，保留已有的足部点规整。连续路径与三维回投左右相反且满足接冰判据，至少五个曝光才报警，最多连两个证据空缺，明确支持当前轨迹时断开。此方法的触发不依赖网络预测或 YOLO 投票。两者的资料保留给复核。两版均未用复核区间决定报警。
- **复核优先级**在看到旋转的重复报警后追加。只在整段的每个曝光都有同侧旋转支撑记录、该脚刀刃低于 5 厘米且支撑概率大于 0.40、对侧刀刃高于 5 厘米时标低优先级。未删去任何原始报警，优先级本身不证明原轨迹正确。

## 误报口径

已知错段用文件中所指的历史原片复核记录，先逐帧核对旧版脚序全反、修订版全对。旧版计直接命中、连段覆盖及漏报。修订版同一时段统计误报与真负例。仅此处有逐帧对照，修订版对照不会混入四套主测试的报警数。

全片按每段连续报警列一条。第四列从直接命中中选两检测器共同反对且投影间距最大的帧，缺少共同票时从直接命中中选最大间距帧。第一至三列包含进入、起点，五至七列包含终点、离开。结合七列原画面和已有支撑记录作 [AI 估读](../events/ankara_2026/motion_identity_review.json)。初版有二次判断的保留初读。已有记录也可能用于原拟合，自由滑的旋转范围是暂估。按代表帧估读方向比较当前投影，沿该方向相差不足 15 像素或看不清的单列。已知区间相交时优先计为命中段。不能从这些抽查结果推算全片逐帧误报率。

## 复现

在仓库根目录执行。已有 identity_v1 的图像缓存时可以从 scan 重跑。模型参数沿用 field_v1。输入或代码有变化时使用新的运行名。重新生成读点时先检查原片，再登记代表曝光与判断。原有复核记录按节目、版本、区间两端和代表帧精确匹配。

~~~powershell
$env:PYTHONPATH = 'src;.'
$env:PYTHONIOENCODING = 'utf-8'
$config = Get-Content -LiteralPath configs/storage.json -Encoding UTF8 -Raw | ConvertFrom-Json
$vision = Join-Path $config.data_root 'runtime_tools/vision_cuda/Scripts/python.exe'
$body = Join-Path $config.data_root 'runtime_tools/body_cuda/Scripts/python.exe'
$trials = 'events/ankara_2026/motion_field_1218.json'
$review = 'events/ankara_2026/motion_identity_review.json'
$run = 'identity_repeat'
& $vision -B -m experiments.motion_identity images --trials $trials --run $run
& $body -B -m experiments.motion_identity scan --trials $trials --run $run --model field_v1 --paired stefania_gladki_fs
& $body -B -m experiments.motion_identity panels --trials $trials --run $run
& $body -B -m experiments.motion_identity_report compare --trials $trials --run $run
& $body -B -m experiments.motion_identity_report report --trials $trials --run $run --review $review
& $body -B -m unittest discover -s tests -p 'test_motion_[fij]*.py' -v
~~~

输出在数据盘赛事根目录的 `qa/motion_jepa/<run>/`。打开 `report.html` 按结论查看原片裁幅。`review_first.csv` 是连续追踪的优先清单，`alerts.csv` 保留两种方法的主测试结果，`known.csv` 保存配对区间，`metrics.json` 给出统计和模型摘要。每个节目的 `*_scan.npz` 保留原判据与逐帧标志，`continuity/` 中另存追加对照。零帧命中的区间照常记入分母。
