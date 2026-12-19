# 共同场地与时变 PTZ 候选对照

`python -m rinkspace ptz-experiment` 复用[逐曝光审阅](PTZ_AUDIT.md)的原始读点。它只在数据盘的独立目录生成候选，登记几何、节目相机、人工确认和观测角色都保持原状。当前实现针对两个后排靶圈和独立 Lane 的 155 参数布局。没有自动换版操作。

## 运行

在仓库根目录用 PowerShell 执行。先按[第一阶段说明](PTZ_AUDIT.md)完成全部镜头的 geometry 和 pixels。确认[实验配置](../events/ankara_2026/ptz_experiment.json)的 job、audit、原生库路径和 SHA-256 对应当前数据。首次运行时指定新目录，复核现有结果时加 `--resume`。

```powershell
$env:PYTHONPATH = "src;."
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment `
  --spec events/ankara_2026/ptz_experiment.json `
  --out events/ankara_2026/qa/ptz_fit_1212 `
  --workers 5 --resume
```

输出相对于 `configs/storage.json` 的 data_root。完整运行依次建立法方程、拟合、回放和汇总。也可以给上述命令增加以下参数。

| 参数 | 作用 |
|---|---|
| `--stage normals` | 逐镜在登记和共享机位两组初态上调用原生 CUDA 线性化。消去局部增量，合并全节目方程，生成共享参数和扰动方案 |
| `--stage fit` | 使用已求的共享增量和每镜回代结果。原生 GPU 稀疏 LM 重拟合每镜的 PTZ，最多并发两个常驻任务 |
| `--stage replay` | 只回放候选已经齐全的镜头，允许断点续跑，不生成全片结论 |
| `--stage compare` | 要求所有镜头完成。重用校验通过的逐镜回放，做原片弧线复读、同点复测、持续与单帧退化检查，生成离线 HTML 和明细 |

复用时检查第一阶段文件签名、原片与登记绑定、因素代码、求解实现、原生库、候选与回放哈希。换输入、换求解实现或改变先验时另用新目录。启动全量拟合需要匹配的原生 CUDA 与 cuDSS 环境，见 [SOLVER.md](SOLVER.md)。CPU 单元测试为 [test_ptz_experiment.py](../tests/test_ptz_experiment.py)。

## 比较对象

| 键 | 开放量 | 保持项 |
|---|---|---|
| baseline | 无 | 登记场地与当前相机 |
| ptz | 各镜 pan、tilt、log(f) | 登记物理相机与场地 |
| shared | 同一安装时期和机位共享支点 XYZ、整帧读出时间，各镜重拟合 PTZ | 场地固定，其他机身、光学和杠杆参数采用共享初值 |
| radius / centres | 分别只开两个内圈半径，或只开两个圆心 XY | 相机和其余场地量。两个子问题均由冻结相机的完整法方程重新求解 |
| rings | 两个圆心 XY 和各自内环半径 | 登记相机固定 |
| local_rings | 圆心和半径，另重拟合各镜 PTZ | 登记机座和读出 |
| joint | 共享机位、逐镜 PTZ、圆心和内环半径 | 其余共享初值 |
| minus / plus | 固定信息损失最大的一个场地量在联合解两侧，分别重估其他量 | 本次步幅为 ±1 cm |

圆心变化带动同心圆及依赖它的线条，所有几何使用原生路径生成器。半径只动指定内环。两份场地快照分别保留素材和坐标基准，起始靶圈必须一致。共享初值从任务绑定的 alternative 取得，逐安装逐机位验证相同。无 alternative 的镜头用原相机视向和虚拟三维网格初始化，网格不进入观测。缺少安装时期的节目按节目隔离，同一节目同一机位仍共用支点。共享候选与登记初态的光学参数也可能不同，比较两者时不能将全部差异归结于机位共享本身。

## 计算及证据

1. **同一批观测。** 以源视频整型 PTS、原生时基和原有镜内时刻索引，不跨切点。所有当前有效原始材料行 `current & keep` 均参加。固定点二维，滑动轮廓取原路径一阶法向，三窗及双读法通过的圈端只用对应坐标。原读数不随候选移动。重复轮廓按实体和曝光平衡，12 行以上使用平方根降权，固定点权重 1.5，门洞提示行再乘 0.05，遮挡提示的圈端乘 0.7，Huber 转折为 3。旧包、拒绝内容和未准入读点仍在第一阶段。
2. **镜内运动。** 三次样条增量叠加到原控制网，本次每六个原控制间隔一档。控制量、一次差分、二次差分以各自初值为先验。相邻曝光的原片位移按可辨方向和残差加权，支持权重合计至少 4 才构造镜内运动差分约束。回放逐点重投影光流锚点，在屏幕分区后聚合。首行、中心、末行和相邻曝光中间时刻检查模型状态。中间时刻的偏折来自模型。
3. **共享量。** 对每镜线性化的局部 PTZ 块做稀疏 Schur 消元。共享量在两套初态分别作一步带软先验的高斯牛顿更新，再固定共享量，对每镜进行非线性条件拟合。原生求解停止原因逐镜保留。谱以对角线归一化，阈值为最大特征值的 10⁻⁶。机位消元前后对角信息的相对损失用于选择扰动轴。局部运动先验、固定光学量和初值都会影响结果。
4. **回放。** 每版都在原像素上重算滚动快门、曲线极值和线交点。滑动行沿原材料在允许区间内迭代重定位，保留最小距离处的法向残差。仅比较各版共同有效曝光，丢失量单列。全场轮廓先按路径再按曝光取中位，各材料分组先在曝光内取中位。近远分组按登记相机所在半场划分。固定点偏差以材料交点或已知定点为参照。冰面位移和活动区位移是同一像素相对登记解的反投距离，活动区采用最大人物框底部中点，不能直接解释为刀刃位置误差。
5. **分开检查圈宽与位置。** 同一圈同帧两端实测减投影记为 L、R。中点偏差取 (L+R)/2，半宽偏差取 (R−L)/2。两个圈同时可见四端时比较中点相对偏差。两圈同侧间距单独按原片绝对距离减投影绝对距离计算。优先段以第一阶段的梯度一致性、14 px、同符号、最多相隔 3 帧及至少 10 次命中重建，固定命中曝光复测。没有根据候选好坏换帧。
6. **端点之外的弧线。** 在登记解下，对左右端均无遮挡提示的各内圈沿 48 个方向取 0.68–1.32 倍半径的 65 点 YUV 剖面。只用横向落在中间 65% 的弧线，过滤框遮挡、画外、弱反差、端部不平或多次上穿的剖面。直径两端配对取亮度半对比半径，至少三组直径才报中位偏差。色度只计 U 或 V 两端相差至少 6 级的方向。该检验与端点共用原片和登记投影，作为解释读边偏差的补充证据，不回灌拟合。
7. **自动筛查。** 监测邻圈、Lane、其他冰面、近远板与广告、固定点相对登记恶化超过 1 px，固定点反投超过 2 cm，背景速度差超过 0.25 px/帧、加速度差超过 0.35 px/帧²，帧间偏折超过 0.5 px。连续至少六次曝光才计持续段，跨指标并集去重。单曝光最坏增量另存，达到对应幅度十倍时另报。还检查覆盖、尾部、机位分组、活动区 P95 位移及原优先段残差。这些是本轮筛查设置。

## 输出索引

| 文件 | 内容 |
|---|---|
| `index.html`、`result.json` | 全量、机位、节目和安装时期对照，失效、停机、持续退化与最坏单帧。按曝光聚合，曝光多的镜头影响更大 |
| `common.json`、`reduced.npz` | 共享参数变化、局部谱、相关性和降维方程。场地按 targets 排列，每圈 X、Y、内环半径为 cm。机座按 mounts 排列，每组 XYZ 为 cm、读出为 ms。两个限制子问题另见 result 的 common.variants |
| `windows.csv`、`widths.csv`、`arcs.csv` | 原优先段同点复测，左右中点和半宽的有符号误差，原片弧线复核。windows 的 audit_signed 保留原方向，各版列为绝对误差中位数 |
| `metrics.csv`、`peaks.csv`、`regressions.csv` | 逐镜覆盖和分位数，逐镜逐指标最坏增量，连续退化及原片时间。ratio 是增量除以该项筛查幅度 |
| `cameras.csv`、`fixed.csv` | 输入和回放哈希、拟合步数、停机、初末代价及固定冰面点逐条反投距离。代价只供同一次局部拟合内部比较 |
| 每镜 `registered.npz`、`pooled.npz`、`parameters.npz`、各拟合键的 NPZ | 两组局部方程、条件回代矩阵、机位和场地变化、候选控制网、原时钟及求解轨迹 |
| 每镜 `scores.npz`、`*_replay.npz`、`arc_check.npz`、`comparison.json` | 用 names 和 pts 查候选与曝光，rows 映射第一阶段原行。重投影法向或固定点误差、逐圈端点、四向间距、时刻及中心、反投、径向采样及回放校验。无有效双端的镜头不生成弧线文件 |


## 从整套节目登记结果核对同帧邻圈

重复指定 `--grid` 会进入整套节目对照。使用同一赛事、同一场地、安装编号有交集的两套或更多已登记重建。此模式从登记文件、原片、相机解、最终观测包和历史包开始，不需要前一节的审阅目录。机位由节目分镜和赛事 `ptz_identity.json` 的 `flank_mounts` 决定。目标与参照圈沿用实验配置的 `targets`、`controls`。默认按镜头串行计算以限制显存占用。

以下命令使用本节已完成的计算，重新生成原画和表格。首次复算可换用新的数据盘相对目录，去掉 `--resume --stage compare`，执行全部阶段。

```powershell
$env:PYTHONPATH = "src;."
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment `
  --spec events/ankara_2026/ptz_experiment.json `
  --grid events/ankara_2026/programmes/inga_gurgenidze_sp/grid_ice_1213.json `
  --grid events/ankara_2026/programmes/jessica_jurka_sp/grid_ice_1213.json `
  --out events/ankara_2026/qa/parallax_1213/lane `
  --view inga_gurgenidze_sp/2262016 --view inga_gurgenidze_sp/2266112 `
  --view jessica_jurka_sp/781056 --view jessica_jurka_sp/1517312 `
  --view inga_gurgenidze_sp/480512 --view inga_gurgenidze_sp/484096 `
  --resume --stage compare
```

1. `normals` 校验原片、冻结场地、机位、登记相机、整数 PTS、遮挡框、观测与读数来源，按镜头还原全量法方程。原生 GPU 求导保留 29 个机头自由度及每圈 X、Y、三个半径和后排道线独立偏移。只消去镜内 PTZ。结构修改会重建所有相关路径。历史观测照原权重进入同一镜头，保留历史广告几何。另存穿过靶心的线读数与试降权的条件方程。
2. `fit` 比较局部假设。每次先得到受限的一步改变量，再回代 PTZ，用完整滚动快门投影重算图像极值。相机控制以每套节目每个安装编号为组。`tied` 和 `tied_joint` 把弧尖机位统一到同一绝对机头姿态和物理参数，含基准差和局部坐标变换。相机对照 `camera` 与联合版使用同一组补充观测。`joint` 对每组的线性化代价增幅加 0.2% 预算，该预算只用来选择试算方向。`cross` 将其他机位的形状和间距项权重乘四，检验结果对取权的敏感性。
3. `replay` 对 `camera`、`inner`、`joint`、`cross`、`chord` 逐曝光重搜曲线位置，复核全部原始行、历史行和镜内区间。角点按两维距离计，普通轮廓按法向计。`chord` 固定 `cross` 的场地和机头，将新增穿心疑点及其同帧同路径重合历史读数的权重乘 0.05，单独回代镜内 PTZ。未改变权重的镜头复用 `cross`。所有疑点保留在全量统计中。
4. `compare` 复验候选绑定和时钟，导出原片对照 `events/ankara_2026/qa/parallax_1213/lane/index.html`（位于数据根下）。数字键 0–6 切换版本，方向键切换原片时刻。可重复追加 `--view 节目编号/整数PTS`。多阶段运行需在相同输入、相同顺序与相同目录下使用 `--resume`。算法变更后用新目录重算。

### 读表

- 每节目 `shape.csv` 记录成功和失败的原画读数。双圈可见及已有成对弧尖的帧优先，其他视角按曝光序号稀疏复读。冻结版投影给出采样区域和倾斜方向，原片亮度拟合椭圆位置、宽高、残余倾角和模糊程度，遮除人物与转播图层，跳过中心白点。新增复读有质量门槛，原有观测零留出。
- `measurements.csv` 的横偏按观测减投影，宽差为全宽之差。`pairs.csv` 的间距残差取同节目、同镜、同 PTS、同读法下第二圈横偏减第一圈横偏。这里的中点是左右图像极值的中点。原弧尖与整圈复读会重用像素，按读法分列。整圈与间距也进入部分候选的拟合，分位数反映同源复投。连续帧的贡献按镜头、目标及配对各限为 20 个等效读数。
- `views_summary.csv` 列出各假设的样本量、绝对误差分位数和有符号中位数。`parameters.csv` 中场地改变量为厘米，机头为原生物理参数，`predicted_delta` 是原方程在共享参数方向的二次近似，未含权重变化。结果为局部试算，尚未做多轮非线性收敛。
- `replay.csv` 按当前观测行、历史行、机位与材料分列。`central.csv` 用两肩是否在内色带、两端是否靠近对侧边缘、中央白点及横向物理宽度检查穿心读数。标志不依赖像素残差。`old=1` 表示此前已降权。`coverage.csv` 与 `exposures.csv` 保留零读数帧、无光流区间、支持数和模型帧间弯曲。`fixed.csv` 固定历史交点的原始参照坐标，以厘米对比反投。所有运行数据写入 AssetStore，登记文件保持原样。


## 材料重新识别与多轮联合优化

输入沿用上节相同顺序的登记版和已完成对照的目录。新的输出目录放在数据盘，必须与单步目录、节目登记目录分开。首次运行用 `--stage all`。分段运行按 `normals`、`fit`、`replay`、`compare` 顺序，继续相同输入时加 `--resume`。未完成的一轮会从上个完整检查点重算。更改观测或求解算法后另用新目录。

```powershell
$env:PYTHONPATH = "src;."
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment `
  --spec events/ankara_2026/ptz_experiment.json `
  --grid events/ankara_2026/programmes/inga_gurgenidze_sp/grid_ice_1213.json `
  --grid events/ankara_2026/programmes/jessica_jurka_sp/grid_ice_1213.json `
  --joint-from events/ankara_2026/qa/parallax_1213/lane `
  --out events/ankara_2026/qa/joint_1213 --workers 3 `
  --view inga_gurgenidze_sp/2262016 --view inga_gurgenidze_sp/2266112 `
  --view jessica_jurka_sp/781056 --view jessica_jurka_sp/1517312 `
  --view inga_gurgenidze_sp/480512 --view inga_gurgenidze_sp/484096 `
  --view inga_gurgenidze_sp/436736 --view jessica_jurka_sp/784384 `
  --view jessica_jurka_sp/880384 --view jessica_jurka_sp/2258176 `
  --view inga_gurgenidze_sp/969984 --view jessica_jurka_sp/561664 `
  --view inga_gurgenidze_sp/2254592 --view jessica_jurka_sp/774656 `
  --stage all
```

### 从原片判别材料

复查每镜现版非固定的实测线剖面。对读宽至少 6 像素或曾标疑的剖面，沿原法向反投五点，检查色带、白心、横跨距离和旧标记。筛选只限定复读范围。原片按原生整数 PTS 取亮度平面，屏蔽选手框和转播层。除中心剖面外，在原切向正负 12、24、40、64、96 像素另取十条平行剖面。按四道边界的投影交点、白心是否可分及原读宽选择两侧候选。对直线、弯线和色带使用相同的中心和宽度锚点，比较邻近剖面的相对走向与两侧反向亮度变化。中心剖面不参加走向打分。

`identity.csv` 可由节目、镜头、PTS、行号和原剖面索引追溯。绑定 1 为邻近剖面的双侧走向支持，2 为自身双侧证据较弱且同帧、同圈、同色带模式下 90 像素内另有至少两条直接支持，0 保留旧读法。几何参与筛选和匹配，表内降幅需结合未改绑读数及原片检查。原图、扫描值、候选、旧权重、原误差、修正误差与新旧坐标分层保存。由原中点沿法向加减半读宽恢复两侧，每侧乘原权重的 1/√2，保留既有弱权。拟合时分别求法向，汇总时取两侧误差的均方根，每条原剖面只占一行。旧绑定在最终相机上的有符号残差另列。

### 联合优化和复核

- 全部原观测和历史约束参加拟合。每轮按镜头重新投影，重建 GPU 稀疏法方程并消去连续 PTZ，更新同帧圈距和轮廓信息。按节目与安装编号共享 29 个物理参数，所有节目共用两座靶圈的圆心、三档半径和两条后排道线独立偏移，重新生成相接曲线。限制相对登记值累计位移，圆心单轴 7 厘米、半径 4 厘米、道线 8 厘米，机头每项半个原生参数尺度。其余场地结构沿用输入。
- 对真实投影和鲁棒代价回溯试步。代价包括控制曲线、场地和相机先验，轮廓与间距沿用单步加强其他机位的取权。每个接受步记录检查点。相对降幅小于 0.0001、最大控制量调整小于 0.015 或回溯无下降时停止。保留 `iterations.json` 与 `rounds.csv`，分别检查总代价和各材料退步。
- 用最终曲线位置复投每行，逐曝光与镜内区间重算运动。原绑定、只改材料、前版单步 `cross`、本轮联合共用同一原片。后三组的剖面身份和两侧坐标相同，单步相机沿用前版。按路径比较时剔除已经改绑的行，另列改绑组和其余组，全量仍按原行数统计。`common_shift.csv` 固定相机和圈距，平移双圈复投原有各圈读数，检验中心改动在不同机位上的代价。
- 数据根下的原片对照 `events/ankara_2026/qa/joint_1213/index.html` 可用 0–4 切换原画和四组结果。红叉为被改绑的旧中点，蓝叉为同一剖面的两侧。`candidate.json` 绑定 `candidate.npz` 中的完整场地向量、原生时钟、各镜头控制曲线与物理机头，供独立复核。不会覆盖登记或改变默认入口。


### 局部退步

`regressions.csv` 使用同一剖面、同一路径的未改绑非固定观测，按曝光、路径编号和法向主轴分组。组内至少四个点、旧绝对误差中位数不超过 3 像素，联合后中位数增加至少 2 像素且超过半数点增加至少 1 像素时列入复核。表中 x、y 给出平均位置。这些条件只筛选复核画面，保留全部求解和验收读数。页面按节目、机位和材料大类选增幅最大的一组，可直接跳转原片对照。

## 快速横摇与跨机位双圈

在已有逐行联合复投的基础上使用 `--balance-from`。保留 `--joint-from` 指向同一套基础法方程，输入和输出都经 AssetStore 解析。以下命令用于安卡拉两套短节目，换节目时同时替换输入登记、两级来源、输出位置和可选的复核时刻。

```powershell
$env:PYTHONPATH = "src;."
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment `
  --spec events/ankara_2026/ptz_experiment.json `
  --grid events/ankara_2026/programmes/inga_gurgenidze_sp/grid_ice_1213.json `
  --grid events/ankara_2026/programmes/jessica_jurka_sp/grid_ice_1213.json `
  --joint-from events/ankara_2026/qa/parallax_1213/lane `
  --balance-from events/ankara_2026/qa/joint_1213 `
  --out events/ankara_2026/qa/balance_1213 --workers 3 --resume `
  --view inga_gurgenidze_sp/2254848 --view jessica_jurka_sp/776704 `
  --view inga_gurgenidze_sp/2254592 --view jessica_jurka_sp/774656 `
  --view inga_gurgenidze_sp/2262016 --view inga_gurgenidze_sp/2266112 `
  --view jessica_jurka_sp/781056 --view jessica_jurka_sp/1517312 `
  --view inga_gurgenidze_sp/969984 --view jessica_jurka_sp/561664 `
  --view jessica_jurka_sp/1391616 --view jessica_jurka_sp/1170944 `
  --view jessica_jurka_sp/1660928 --view jessica_jurka_sp/784128 `
  --view inga_gurgenidze_sp/2294784 --view jessica_jurka_sp/776448 `
  --view jessica_jurka_sp/782080 --view inga_gurgenidze_sp/2264576 `
  --view inga_gurgenidze_sp/2270976 `
  --stage all
```

`--stage normals` 复读竖边并估计读出时间，`fit` 解算场地和相机，`replay` 逐行复投并计算镜内运动，`compare` 导出网页、参数和分项表。分段执行时给每次调用加 `--resume`，额外时刻只在生成网页时需要。改变算法后用新输出目录。续算核对上轮联合的观测包和相机、两版几何绑定、竖边原始扫描、读出时间、试算与复投记录。每个镜头的 `_pan.npz` 保存原始扫描，复投文件统一用 `_replay_<版本>.npz`。既有节目登记和共同场地不随实验改变。

### 横摇观测和相机时序

1. 在原生整数 PTS 读取亮度平面。按登记投影定位完整可见的较高广告竖边，沿高度取 35 个位置，各向左右搜索 60 个原画像素。排除转播图层和人体遮挡，检查两端亮度平台、对比度、单调性和 10%、50%、90% 三个过渡点。先保留全部原扫描，再按竖向跨度、同向性和离散度判定有效边。亮度 10% 与 90% 两点的中点和 50% 位置分别计分，同源读法存在相关性。
2. 用滚动投影在读出时间正负 1 毫秒处的斜率差估计响应，每条实体边消去常量倾斜。只在安装编号相同、参考读出时间相差超过 5 毫秒、各节目估计值在 0–18 毫秒且分歧缩小到原来一半以内时，尝试共享各节目估计的中位数。读出时间描述上下行的时差。镜内连续 PTZ、行时刻和背景运动项一并重算，不移动原片 PTS。
3. 每条有效副机竖边取五个真实扫描位置，按模糊宽度和离散度分摊权重。对本帧信息较少的广告横向约束给予有限补强。对连续曝光都有支持、水平速度绝对值至少 800 像素每秒、过渡宽度大于 10 像素且噪声低的边，在两种中心读法外加 `1 + 0.035 × 宽度` 像素的余量，只对范围外的偏离加罚。失败扫描、原读点、历史观测和原弱权都保留。新读数单列，重复采样不增加主表原读数计数。

### 共同场地和局部退步

- 对照页数字键 0 为原片，1 为登记相机按上轮纠正后的材料身份计分，2 为上轮联合。3 和 4 依次增加副机时序与竖边，保持场地固定。5 保护上轮退步的圈形并加强同帧间距。6 同时保护围挡和广告。7 为两套节目共用一个比例的折中，按主机广告、围挡和目标外圈的 P95 预估选择，再复算副机连续 PTZ。8 同时加强圈形与相对间距。9 为限制局部退步的候选。各列均重新检查原生物理投影。
- 保护对象由上轮复投自动选出。未改绑圈边读数至少 250 条、原 P95 低于 3.5 像素、上轮增加超过 0.25 像素且超过 10% 时，提高相应材料权重。联合阶段固定各机位的读出时间，迭代其余物理参数和全部 PTZ。三次联合优化的代价使用不同权重，只在各自阶段内比较。
- 最后一轮从第 4 版开始，用原生三维投影雅可比区分场地位移和相机响应。共享圆心、三档半径及道线参数，每个节目和安装组合共用一组相机系数，非负且和不超过 1。候选方向取第 5、6、7 版和第 8 版的第一个接受步。保留早期步用于控制过大的整体移动，第 8 版仍展示收敛结果。系数作用于物理机头参数与整镜控制曲线。解算结果重新搜索每条材料路径上的对应点，重新投影并核查每行、每个区间。
- 用同曝光、同路径、同法向主轴至少四条未改绑非固定读数建组，登记绝对误差中位数不超过 3 像素的组进入保护范围。求步时用有符号均值近似，软限取登记中位数加 1.25 像素和第 4 版均值绝对值加 0.05 像素的较大者。验收仍按原始绝对误差中位数和组内退步比例重算。各材料权重是本次对照的工程取值，详见 `regions.json`。
- `verticals.csv` 每边每曝光一行，有符号横偏为原画测量减投影。正值表示投影在测量左边。`motion.csv` 以背景水平速度分段。`coincident.csv` 仅比较同时读到复测竖边和冰面的同一快速横摇曝光，每帧一票。`previous.csv` 固定复查上轮告警，`regressions.csv` 重扫本轮全片。`pairs.csv` 和 `views_summary.csv` 分开记录整圈与弧尖。间距使用同帧两圈水平中点之差，仍需检查单圈位置。时刻密集的短段不能当作多个独立机位。


### 复查旧读点触发的广告告警

`alerts.csv` 按节目、镜头和版本列出告警组数和涉及曝光数。`edgecheck.csv` 合并上轮和本轮的广告横向告警，仅复读模板里的直竖边。`previous` 和 `current` 指明告警来源。同一曝光、同一路径即使触发两次也只复读一次。

用原始登记投影定位，在原生亮度平面重采样半宽 30、42 像素的两套窗口。窗口触碰画面边缘时向内平移，最多移动半个半宽。超出有效范围的剖面不用外推像素补齐。每窗取 35 个高度和 121 个横向位置，按实际采样间隔还原像素坐标，每个高度保留掩膜。两次复读均通过且竖边中心相差不超过 1.5 像素时，取两次有符号偏差的均值。表中 `change` 与 `vs_registered` 分别表示候选相对上轮和登记版的绝对误差增量。证据不足时保留 `insufficient` 或 `disagree`。双窗口共用原片，仅用于告警复核，不追加到拟合或修改原告警。原始条带、扫描位置和接受标记保存在相应镜头的 `_edgecheck.npz`。


## 固定上轮场地复查副机横移

`--shift-from` 指向上一节带局部保护的完整结果。`--balance-from` 和 `--joint-from` 仍指向它使用的联合解和基础法方程。三层输入、各节目原登记、输出目录分别核验。以下命令复现本次比较。省略 `@views` 可只看自动选出的案例。

```powershell
$env:PYTHONPATH = "src;."
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$eventRoot = "events/ankara_2026"
$qa = "$eventRoot/qa"
$points = @(
  "inga_gurgenidze_sp/2254848", "jessica_jurka_sp/776704",
  "inga_gurgenidze_sp/2254592", "jessica_jurka_sp/774656",
  "inga_gurgenidze_sp/2262016", "inga_gurgenidze_sp/2266112",
  "jessica_jurka_sp/781056", "jessica_jurka_sp/1517312",
  "inga_gurgenidze_sp/969984", "jessica_jurka_sp/561664",
  "jessica_jurka_sp/1391616", "jessica_jurka_sp/1170944",
  "jessica_jurka_sp/1660928", "inga_gurgenidze_sp/2170112",
  "jessica_jurka_sp/1723136", "jessica_jurka_sp/1460224",
  "jessica_jurka_sp/781824", "jessica_jurka_sp/2538752",
  "jessica_jurka_sp/1799424", "jessica_jurka_sp/2036480",
  "inga_gurgenidze_sp/1916928", "inga_gurgenidze_sp/2336768",
  "inga_gurgenidze_sp/2167808", "inga_gurgenidze_sp/2220288",
  "inga_gurgenidze_sp/1301248", "inga_gurgenidze_sp/2199552",
  "jessica_jurka_sp/1460736", "inga_gurgenidze_sp/2258944",
  "inga_gurgenidze_sp/2258432", "jessica_jurka_sp/1498880",
  "inga_gurgenidze_sp/2266624", "inga_gurgenidze_sp/2268416"
)
$views = foreach ($point in $points) { "--view", $point }
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment `
  --spec "$eventRoot/ptz_experiment.json" `
  --grid "$eventRoot/programmes/inga_gurgenidze_sp/grid_ice_1213.json" `
  --grid "$eventRoot/programmes/jessica_jurka_sp/grid_ice_1213.json" `
  --joint-from "$qa/parallax_1213/lane" --balance-from "$qa/joint_1213" `
  --shift-from "$qa/balance_1213" --out "$qa/shift_1213d" `
  --workers 3 --resume --stage all @views
```

- `normals` 从原片亮度平面重取整圈和副机冰线，保留原始剖面、遮挡、失败状态和同源整数 PTS。整圈用 0.92 和 1.10 倍范围分别拟合，检验亮度、可见性、模糊和两窗差异。目标与对照圈都进 `contours.csv`，通过复测的重投见 `repeat.csv`。
- `fit` 固定上轮完整场地和副机读出时间。其余机位沿用上轮解。用所有原始读数、历史读数和原材料改绑重建稀疏法方程，增加整圈投影中点、同帧双圈平均横偏及间距、原画竖边、对横移敏感的冰线和局部保护项。保留原有背景运动约束。短时孤立的双圈共视降低成对项的权重。按节目和实际安装组合求一个有阻尼的机头增量，再回代每镜连续 PTZ。机头步长限于每个归一化参数正负 0.5。`fit.json` 的原数据代价单列，局部保护和同帧项另计。
- `replay` 全量复投，检查每个曝光和同镜相邻曝光之间的中点。`compare` 核对上轮与本轮的时钟、读点、共有场地、非副机解和回放哈希，再生成 `candidate.json`、`candidate.npz` 和原片对照页。数字键 0 至 3 依次为原片、登记、上轮和本轮。`--resume` 复用匹配的原画和求解记录。改变求解方法后另选输出目录。

### 两类横偏与原画复核

`line_x.csv` 收录副机上主法向接近水平、未改绑且未固定的冰线。按测得的像素行在相同路径的局部分支求交，用原画线宽中点减去交点横坐标。只有两个窗口一致、材料无歧义且能求交的读数进入横偏比较。拟合前用上轮可求交的稳定读数补强，每帧限制总权重。复测整圈、局部退步和连续异常用于复核。所有复测与原观测共用原片，均不增加原始读点总数。

`lateral.csv` 分列完整轮廓、弧尖及双窗整圈。横偏以原画减投影，正值表示网格偏左。轮廓的横向中点取投影左右极值的平均。先对同帧两圈的有符号偏差求均值和差，再统计绝对值。`synchronous.csv` 按节目、镜头和整数 PTS 关联同一曝光的双圈、广告竖边和冰线。多条竖边先在帧内取中位数。缺测保持空白，避免拿相邻时段替代。

`icecheck.csv` 合并最近三轮局部退步告警及上轮、本轮的持续高残差。每个原读点沿法向用两种范围重新取样，每窗另取三个不同的切向位置。避开人体和转播图层。冰线须看见两侧，圈边检查明暗方向。两窗位置相差至多 1.25 像素，线宽差至多为 2 像素与平均线宽 25% 中的较大值。每组至少三条且至少半数组员通过才比较原画法向偏差，保留 `disagree` 和 `insufficient`。两次读到同一明暗过渡仍可能来自交叉材料。

`persistent.csv` 记录同镜、同路径、同主法向每帧至少四条原始非固定且未改绑读数、绝对误差中位数连续至少六帧达到 6 像素的片段。`runs.csv` 汇总本轮各段的起止 PTS、复读通过数、其中仍达到 6 像素的帧数及峰值位置。后者按段计数，复读时不要求这些高值帧相邻。各条线、各圈边可在同一时刻分别触发。


## 同帧景深偏差与持续混读

`--depth-from` 使用上一节的完整结果。沿用上节的 `$eventRoot`、`$qa` 和 `$points`。这里增加的时刻只影响对照页。目录均相对于 AssetStore 数据根。

```powershell
$extra = @(
  "inga_gurgenidze_sp/1923840", "jessica_jurka_sp/1741312",
  "inga_gurgenidze_sp/920576", "inga_gurgenidze_sp/687104",
  "inga_gurgenidze_sp/2303232", "jessica_jurka_sp/742912",
  "jessica_jurka_sp/2438656", "inga_gurgenidze_sp/1245440",
  "jessica_jurka_sp/1911040", "inga_gurgenidze_sp/763904",
  "jessica_jurka_sp/596480", "jessica_jurka_sp/2064384",
  "inga_gurgenidze_sp/1930496", "jessica_jurka_sp/1050880",
  "inga_gurgenidze_sp/914176", "jessica_jurka_sp/1860608",
  "jessica_jurka_sp/1838336", "inga_gurgenidze_sp/1941248",
  "inga_gurgenidze_sp/759808", "inga_gurgenidze_sp/2397184",
  "jessica_jurka_sp/919808", "jessica_jurka_sp/1062144",
  "jessica_jurka_sp/688640", "inga_gurgenidze_sp/1280512",
  "inga_gurgenidze_sp/1281792", "inga_gurgenidze_sp/2255872",
  "inga_gurgenidze_sp/2256640"
)
$views = foreach ($point in ($points + $extra)) { "--view", $point }
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment `
  --spec "$eventRoot/ptz_experiment.json" `
  --grid "$eventRoot/programmes/inga_gurgenidze_sp/grid_ice_1213.json" `
  --grid "$eventRoot/programmes/jessica_jurka_sp/grid_ice_1213.json" `
  --joint-from "$qa/parallax_1213/lane" --balance-from "$qa/joint_1213" `
  --shift-from "$qa/balance_1213" --depth-from "$qa/shift_1213d" `
  --out "$qa/depth_1213b" --workers 3 --resume --stage all @views
```

### 先解不同距离材料的相对投影

1. `normals` 按镜头载入上一轮完整解。保留所有观测、已改绑的剖面、原片竖边和背景运动项。缓存物理重投法方程及对整圈、冰线、竖边、各区域实际中位位置读点的导数。以源整数 PTS 配对，不跨镜头。
2. `fit` 将同一曝光两圈的平均横偏分别减去每条广告竖边横偏。水平偏差统一为原画减投影，正值表示投影偏左。整个曝光分摊一份相对项权重。另保留双圈各自的位置、间距、冰线交点和分区约束。固定读出时间，两套节目共用场地，每个节目内同一机位共享一个机头。以厘米为单位同时解两圈中心、半径和相接道线的 12 个增量，回代每镜连续 PTZ。八次更新局部保护的生效范围，包括副机冰面和竖边相对上轮的恶化量。保护项为软约束。
3. `models.csv` 是同一线性化点上的分项试算，所有方案都允许重算镜内 PTZ。机座、云台臂、入瞳、镜头、全部机头、仅场地、联合、加保护联合分别列出。`replay` 对实际选中的加保护解作全量非线性复投。逐帧对照时，先取帧内竖边中位数，再求双圈减竖边的有符号差，最后取绝对值统计。`resolved/contrast.csv` 收录上轮、景深解、材料再解三个时点，强制相同的帧和竖边支持。

### 再用真实纹理判别混读

`compare` 先核验景深解，再从冰面双窗一致的读点中找相邻候选。中心法向偏差至少 4 像素时，沿两种预测走向在两侧各取 22、38、58、82、108 像素的截面。两条曲线先移到同一实测像素，以免把靠得近直接当作纹理证据。要求两侧都有支持，合计至少四个截面明显胜出。分支、可见域、遮挡、原始亮度和失败状态保存在 `*_trace.npz` 与 `*_icecheck.npz`。

- 只允许双侧暗线改绑到同类材料。未改动的原测像素及两次复读，在上轮和本轮两套相机下都必须距离候选不超过 3.5 像素，且比原绑定好超过 2.5 像素。同一对路径在前后各四帧范围内至少有三个不同曝光通过。新绑定保留原权重系数的一半，固定点、已拆成两侧边界的剖面和历史证据保持原状。
- 未建模疑点要求双窗一致、偏差至少 5 像素。用实际像素行的相机反投冰面，距原线超过 45 厘米，距采样得到的所有已建模冰线、圈弧超过 35 厘米。同一标签在半径 18 厘米内需要本节目和另一节目各至少六个不同 PTS。保留原坐标、原绑定和 5% 正权重，不补造几何。
- 固定场地和机头，按全部观测法方程重算材料变化引起的 PTZ 增量。对照版各项公共指标始终沿用同一批旧标签。`resolved/materials.csv` 按原行号记录原像素、两种相机下的原绑定残差和最终绑定残差。`resolved/material_runs.csv` 将景深阶段的每段固定下来，在同批双窗复读上重算。新解从头检出的片段另见 `resolved/runs.csv`。两种口径的起止帧可不同。
- 输出根的 `candidate.json` 指向景深解。最终候选及原片对照在 `resolved/candidate.json` 和 `resolved/index.html`。数字键 0 到 3 切换原片、登记版、上轮副机、本轮候选。展开混读位置可看原像素裁切、投影和实测点。默认登记不变。


## 主机圈边、副机景深与跨节目暗纹

`--reconcile-from` 指向上一节的输出根。程序依次核验原始参数、景深解和材料再解。沿用上节的 `$eventRoot`、`$qa`、`$points` 和 `$extra`。以下附加时刻只控制对照页的原片定位。

```powershell
$detail = @(
  "inga_gurgenidze_sp/563456", "inga_gurgenidze_sp/1242112",
  "jessica_jurka_sp/556800", "jessica_jurka_sp/906240",
  "jessica_jurka_sp/1429248", "jessica_jurka_sp/1921536",
  "inga_gurgenidze_sp/688896", "inga_gurgenidze_sp/907008",
  "inga_gurgenidze_sp/1409536", "inga_gurgenidze_sp/2113024",
  "jessica_jurka_sp/590080", "jessica_jurka_sp/1154048",
  "jessica_jurka_sp/2050816", "jessica_jurka_sp/2451200"
)
$views = foreach ($point in ($points + $extra + $detail)) { "--view", $point }
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment `
  --spec "$eventRoot/ptz_experiment.json" `
  --grid "$eventRoot/programmes/inga_gurgenidze_sp/grid_ice_1213.json" `
  --grid "$eventRoot/programmes/jessica_jurka_sp/grid_ice_1213.json" `
  --joint-from "$qa/parallax_1213/lane" --balance-from "$qa/joint_1213" `
  --shift-from "$qa/balance_1213" --depth-from "$qa/shift_1213d" `
  --reconcile-from "$qa/depth_1213b" --out "$qa/match_1213c" `
  --workers 3 --resume --stage all @views
```

### 同一场地上的机位平衡

1. `normals` 复用景深阶段全量观测的法方程。对主机两个目标圈的内、中、外轮廓，按原始行号读取两个不同法向范围和切向取样位置的原画剖面。剔除遮挡，核对明暗极性。原读数与两次复读分摊一个附加项，未确认者仅取原读数并降低附加权重。原始观测全部保留。原片时钟、扫描像素、失败标记、增量导数保存在 `*_arc.npz`。
2. `fit` 固定上轮场地的 12 个增量和原有读出时间。先从材料再解之前的景深解重算节目内同机位共享的机头和镜内连续 PTZ，避免把一次改绑应用两遍。约束主机圈边，副机同时使用同帧两圈减广告竖边、圈间距、各圈横偏与冰线。限制围挡、整幅广告、实测竖边和目标圈以外冰面相对前一轮的恶化。只对参与主副机圈边比较的机头启用这些软约束，权重与迭代数记录在根目录 `fit.json`。
3. `replay` 用原始整数 PTS、物理相机和实际像素行重新投影。根目录 `models.csv` 是线性预测，圈距沿用求解器的第一圈减第二圈。最终对照用 `resolved/contrast.csv`，对每个版本要求同一镜头、同一曝光和同一批竖边。这里和 `side_rollback.csv` 的圈距沿用整圈验收表的第二圈减第一圈，汇总时均取绝对值。
4. `resolved/arc_scores.csv` 分开记录景深修正前、上轮最终、本轮圈边解和本轮材料再解。带 `_reread` 的行只统计通过双窗的同批点。`undo_centres`、`undo_radii`、`undo_surface` 保持上轮最终相机不变，依次撤回上一轮对两圈圆心、半径、整套场地的增量。副机同帧结果见 `resolved/side_rollback.csv`，只重投冰面，竖边位置固定。该试算用于定位冲突来源。

### 用另一节目复核图案

- `compare` 先以原标签回放复核普通混读。即使上轮已经重绑，原标签误差仍从原始行的回放列取。随后从上轮跨节目重复的疑点建立局部暗纹。沿分布较长的一轴每 5.5 厘米取一站，在前后 12 厘米内先按整数 PTS 取另一轴的中位数，再按节目取中位数。每个节目至少 6 个不同曝光，横向绝对中位差至多 10.5 厘米，节目间中心差至多 18 厘米。连续至少四站才成段，遇缺口或位置跳变即断开。`ridges.json` 保存各站的分节目估计和合并位置。
- 在全片沿原材料重查暗纹附近的读数。只有原像素双窗复读稳定、与同向有限段相符、在另一节目和合并轮廓下都优于旧绑定且相邻曝光重复出现，才启用弱约束。原读点保持原坐标和 5% 正权重。合并暗纹法向项的权重系数为原系数的 35%，同一曝光超过 6 点再除以点数与 6 之比的平方根。固定场地和机头，同时限制各区域当前中位偏差的增加，逐镜重算连续 PTZ。
- `resolved/marks.csv` 包含成功与失败的全部候选。原像素到另一节目暗纹的距离记在 `independent`，两窗重读取较大距离记在 `independent_repeat`。两节目共同决定支持范围，相机也使用全部观测。图案近旁另行搜索的浅线只作视觉检查。`resolved/material_runs.csv` 在圈边阶段固定的片段上分别统计原标签、常规改绑和加入暗纹后的高值帧数。`resolved/runs.csv` 单独保留全片从原标签重新检出的片段。
- `resolved/previous_runs.csv` 单独锁定上轮景深解的原始片段，所有已通过双窗复读的曝光都必须重新计分。按节目、镜头、路径、方向和起止 PTS 对齐，比较 `prior_reassigned` 与 `with_ridge_high`。复核成功的旧片段与全片新检出的片段需要分开看。
- 最终实验参数在 `resolved/candidate.json` 和同目录的 `candidate.npz`，与 `ridges.json`、`materials.csv` 配套。`resolved/index.html` 中数字键 0 到 3 依次切换原画、登记参数、上轮景深和本轮候选。点击暗纹裁切标题可回到同一 PTS 的完整画面。


## 副机同帧横偏、端机浅角度冰线与球门区

`--oblique-from` 接完整的 `--reconcile-from` 实验目录。下例沿用上文的 `$eventRoot`、`$qa`、`$points`、`$extra` 与 `$detail`。指定的曝光仅用于对照页，删去 `@views` 不影响选点和求解。

```powershell
$oblique = @(
  "inga_gurgenidze_sp/841472", "inga_gurgenidze_sp/800256",
  "inga_gurgenidze_sp/770304", "inga_gurgenidze_sp/627456",
  "inga_gurgenidze_sp/2380032", "inga_gurgenidze_sp/584960",
  "inga_gurgenidze_sp/578304", "inga_gurgenidze_sp/812544",
  "inga_gurgenidze_sp/798208", "jessica_jurka_sp/915968",
  "jessica_jurka_sp/1432320", "jessica_jurka_sp/799744",
  "jessica_jurka_sp/664064", "jessica_jurka_sp/1474816",
  "jessica_jurka_sp/2161152", "jessica_jurka_sp/2130688",
  "jessica_jurka_sp/2127872", "jessica_jurka_sp/1933568",
  "jessica_jurka_sp/2143232"
)
$views = foreach ($point in ($points + $extra + $detail + $oblique)) { "--view", $point }
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment `
  --spec "$eventRoot/ptz_experiment.json" `
  --grid "$eventRoot/programmes/inga_gurgenidze_sp/grid_ice_1213.json" `
  --grid "$eventRoot/programmes/jessica_jurka_sp/grid_ice_1213.json" `
  --joint-from "$qa/parallax_1213/lane" --balance-from "$qa/joint_1213" `
  --shift-from "$qa/balance_1213" --depth-from "$qa/shift_1213d" `
  --reconcile-from "$qa/depth_1213b" --oblique-from "$qa/match_1213c" `
  --out "$qa/oblique_1213d" --workers 3 --resume --stage all @views
```

### 求解与可追溯性

1. `normals` 核对上轮机头解及材料修订解，复用主机原画剖面。从材料改绑前的相机出发，重算副机和端机物理响应。原始观测仍全部进入法方程。冰线与固定图像行不再相交时，只停用对应的附加水平读数，原行号记在 `*_normal.npz` 的 `failed_crossings` 和 `fit.json` 的 `invalid_x`。
2. `fit` 固定共用场地和读出时间。副机同时限制同帧双圈相对广告的偏差、圈距及共同横偏，避免用一个指标抵消另一个。同帧多条竖边分摊权重。按相同观测分别试算仅 PTZ、附加转轴位置、入瞳、镜头及全部可动机头参数，线性预测见 `models.csv`。实际结果看 `resolved/contrast.csv`，每一版均须同帧、同边。
3. 端机按原始法线纵向分量的绝对值至少为 √½ 筛选浅角度区域，另收所有机位的球门线与球门区。保留两次复读与失败状态。附加约束按曝光、材料和 256 × 64 像素区域分组。先把扫描位移转到投影法线，再比较同向残差。每组至少 3 点，至少 70% 距中位点不足 2.5 像素，才选取真实中位行。场地与机头固定后，在 `compare` 阶段跟踪实测背景运动，限制局部退化，并约束圈距变化。权重和限幅写入 `polish.json`。
4. `replay` 与 `compare` 沿用全部原片曝光、整型 PTS 和镜内区间。原轮次的材料改绑仅在重算后应用一次。跨节目暗纹使用上轮冻结轮廓。主机保持上轮机头，按相同材料规则重新求解 PTZ。旧片段通过 `resolved/previous_runs.csv` 按地址逐一比对，比较 `prior_with_ridge` 与 `with_ridge_high`。新相机全片另行检出片段，两个计数的分母不同。

### 球门线与蓝区轮廓

- `*_paint.npz` 保存原始索引、双窗复读、遮挡和原生 Y、Cb、Cr 剖面。球门区沿切向 −8、0、+8 像素取三条剖面，法向各覆盖 ±44 像素。由亮度升高且蓝色减弱的方向寻找蓝区外缘。与两版物理相机投影的开口半椭圆相交，利用内部点确定哪侧是冰面。闭合直边不作为圆弧。
- 对于原球门线读数，检查是否落在蓝带或其边缘。对于原圆弧读数，检查蓝区出入方向是否相反。同一材料在相邻 ±4 个曝光内须有至少 3 个不同曝光支持。冲突读点保持坐标与标签，保留原系数的 15%。只有新的圆弧读数也稳定重复，且距离两版同向投影均在 13 像素内，才另加弱约束。原始与补测坐标分别写入 `resolved/goal_edges.csv`，未找到圆弧的位置留空。所有候选及失败保存在 `*_blue.npz`。
- `resolved/paint_scores.csv` 和 `paint_frames.csv` 比较固定双窗样本在两版相机下的原标签误差。`goal_line`、`crease` 含各机位，与端机分项有重叠。`fixed_paint.csv` 列出上轮固定片段中的颜色冲突与可重测数量。补测弧与原球门线是不同坐标，补测误差单列，不能据此扣减旧线告警。页面数字键 0–3 对应原画、登记、上轮和本轮。

## 争球圈的共同场地与相机联合优化

使用完整的 `--oblique-from` 结果及其 `resolved` 材料修订解。下例在仓库根执行，沿用本页开头的 Python 环境变量。`--out` 写入数据盘。指定曝光只用于对照页。新实验换用新的输出目录，已有同输入的目录可以校验后续跑。

```powershell
$eventRoot = "events/ankara_2026"
$qa = "$eventRoot/qa"
$bundleArgs = @(
  "--spec", "$eventRoot/ptz_experiment.json",
  "--grid", "$eventRoot/programmes/inga_gurgenidze_sp/grid_ice_1213.json",
  "--grid", "$eventRoot/programmes/jessica_jurka_sp/grid_ice_1213.json",
  "--joint-from", "$qa/parallax_1213/lane", "--balance-from", "$qa/joint_1213",
  "--shift-from", "$qa/balance_1213", "--depth-from", "$qa/shift_1213d",
  "--reconcile-from", "$qa/depth_1213b", "--oblique-from", "$qa/match_1213c",
  "--faceoff-from", "$qa/oblique_1213d", "--faceoff", "ice.A1:centreline",
  "--out", "$qa/faceoff_1213e", "--workers", "3", "--resume"
)
$addresses = @(
  "inga_gurgenidze_sp/771072", "inga_gurgenidze_sp/800256",
  "inga_gurgenidze_sp/1941248", "jessica_jurka_sp/2130688",
  "jessica_jurka_sp/1391616", "jessica_jurka_sp/1170944",
  "jessica_jurka_sp/1660928", "jessica_jurka_sp/937728",
  "jessica_jurka_sp/937984", "inga_gurgenidze_sp/2268928",
  "inga_gurgenidze_sp/1280512", "inga_gurgenidze_sp/1293824",
  "inga_gurgenidze_sp/1299712"
)
$sourceViews = foreach ($address in $addresses) { "--view", $address }
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment @bundleArgs --stage all @sourceViews
```

1. `normals` 校验上轮材料源地址、原始 PTS、机头、连续 PTZ 和场地。选取 155 参数布局中有实测中线的单个争球圈。对所有镜头追加以厘米计的共用 X、Y、半径三列。旧版只含靶圈和直线的增量在读取时补三个零。原始行全部进入原生 Huber 法方程，保留原有材料身份修订和非零系数。额外复读只使用本版未改绑、未降权、未固定的原始中心线点。按原行号保存两组原片剖面、遮挡、失败状态和一致读数。
2. `fit` 在上轮解处构建一个联合增量问题。保留完整的场地梯度、相机与场地交叉项和原始曲率。有争球圈证据的安装组将原始相机梯度乘 0.12，限制旧相机偏离，其他安装组保持原解。沿用上轮的背景运动、双圈间距、相对广告位置以及局部退步保护。蓝区和补充冰面轮廓只增加位移保护项，结果中重算其残差。
3. 两次读数取均值作为一份补充观测，按同一曝光通过点数与 8 中的较大者分摊。对原来较贴合的点保留有界偏好，以 1.5 像素为稳健尺度，另对超过上轮绝对误差 0.25 像素的增量加软约束。每次迭代消去各镜 PTZ，联合求解按节目与安装共享的机头和全体共用的三个场地变量，固定读出时间，再回代各镜。这里的迭代只重估附加权重与增量，原生观测在上轮处线性化一次。参数限幅、先验和迭代过程见 `fit.json`。
4. 用实际三维原语和滚动快门重投，重新寻找曲线最近点，校验仅指定争球圈改变，随后全片 `replay` 与 `compare`。在 `candidate.json` 和 `candidate.npz` 一并导出完整场地、各机位和连续 PTZ。`faceoff_cm` 是相对上轮的三个增量，已包含在 `scene_values` 中。`faceoff.csv` 和 `faceoff_frames.csv` 在相同位置分别列出原始点与同源双窗复读。三种投影为上轮、联合解的场地搭配上轮相机、完整联合解。

## 跨机位圆弧与对径验证

在上一步的输出上单独执行。第一条 `--circle-view` 为争球线，随后依次为同一个靶圈的外圈、中圈和可选内圈。`--circle-control` 可重复，名称不带边界后缀。沿用上面的 `$bundleArgs`。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment @bundleArgs --stage circles `
  --circle-view ice.A4:centreline --circle-view ice.F2:outer `
  --circle-view ice.F2:middle --circle-view ice.F2:inner `
  --circle-control ice.F1 --circle-control ice.F3
```

- `circles/` 使用上述两套候选相机和实验配置中审阅任务的其他已登记节目。校验同名原语的物理坐标与半径相同。每镜从首个曝光起步长 12，读取原片整数 PTS。各圈每 3° 一个位置，由投影导数构造指向圈外的图像法线。排除人物、字幕和窗口越界。原始剖面与相机、原片、遮挡文件的哈希记录在分镜包和 `sources.json`。
- 两窗的起点偏移和像素步长分别为 (−2, 1)、(+2, 1.2)，各使用三条平行亮度剖面。争球线取双侧边界的中点，靶圈按内外极性读半对比度边界。保留失败和色差。反投到冰面后剔除落在靶圈圆盘内的争球线候选。距其他原语至少为线半宽加 4 像素，靶圈至少为 7 像素。另要求每厘米径向变化至少投影 0.16 像素。`groups.csv` 分列复读、净空筛选和最终可比点。筛选只作用于诊断。
- `angles.csv` 按节目、轮廓和场地方向分组，每台至少两次曝光，取端机与主机中位数之差。共见组要求同一曝光至少 2 个争球线点及 6 个外圈点。同机同曝光才能组合两个方向，跨镜头只比较统计量。另列提高色差要求、提高灵敏度、反投方向偏移不超过 3° 以及按节目来源拆分的结果。各组可能重叠。
- `opposite.csv` 将同曝光相反方向的两个径向偏差相加，对照直径。比较梯度峰时保持样本与筛选条件不变。`controls.csv` 另取目标圈与邻圈同节目、同直径方向的交集，空值表示没有配对。邻圈原始结果在 `controls/<圈名>/`，对应校验值在 `controls.csv`。`distances.csv` 和 `spacing.csv` 记录每帧和分组汇总，包括同方向外圈减中圈的带宽变化。
- `models.csv` 在相同方向上用共同平移、共同高度、等比缩放和局部仿射变化解释差异。表中为各轮廓径向差的绝对值中位数，单位为厘米。系数由同一批差异拟合，仅用于比较误差随位置的变化。此阶段不改场地、相机或观测账本。`index.html` 可在原画、投影位置和读点之间切换，按原片时基定位。

整场回放的人工核对独立于上述七套节目。核对源文件、原生 RGB 和整数 PTS 时分别读取 [F2、R2 身份记录](../events/ankara_2026/model_constraints/user_confirmed_F2_R2_source_identity_229188608_20261013.json) 与 [修订轮廓](../events/ankara_2026/model_constraints/user_ice_vision_supervision_20261010.json)。在 PTS 230390528 采用可见掩码，翻转上缘法线，保留下缘方向，沿两条人工轮廓调用相同的 `strips` 和 `ptz_circle_views.readout`。原始样本和复读状态保存在数据盘 `qa/circle_checks_1213/outer.npz`，计数和哈希见同目录 `replay.json`。

## 分离取边、局部尺度与机位响应

接续 `--stage circles` 的输出。下例复用上文的 `$bundleArgs`、`$addresses` 与 `$qa`。场地横向坐标由小到大指定夹住靶心的两条纵线。诊断沿用争球线和靶圈标签、配置中的节目列表、原始读点与摄像机版本。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment @bundleArgs --stage scale `
  --lane-pair ice.lane2:edge2 ice.lane2:edge0
```

- `scale/` 保留 `circles/` 已通过双窗复读的角度，筛除靶圈遮盖的争球线、附近的竞争标线和径向灵敏度低于每厘米 0.16 像素的读数。在靶心周围 16 米内按不超过 20 厘米间隔采样直线，复用相同的整数 PTS、人物掩膜和图像窗口。按图像位置、材料、方向从原始观测分散取围挡与广告锚点。历史包的无穷搜索半径保留原始语义。原片剖面、判定和导数分别由 `sources.json` 与 `rays.json` 索引。
- `comparison.csv` 和 `direction.csv` 固定同一批角度。亮度由暗到亮的 35%、50%、65% 和有符号梯度峰在原片两种采样窗上分别计算，靶圈内外边的极性相反。争球线比较单侧径向误差，外圈和中圈比较同一次曝光相对两端的径向误差之和。每个节目、角度、机位至少两次曝光，先取各机位中位数，再做端机减主机。不同方向可共用曝光。各阈值只在四种读法都可用的地址上比较。
- `band/frames.csv` 要求同一曝光的相反两端都能读清外圈和中圈。两种直径误差的均值表示色带中线直径误差，半差表示色带宽度误差。`band/pairs.csv` 再要求两机位均有重复。`band/controls.csv` 列出相邻靶圈的方向项，在目标靶圈同帧也能估计时附上它的结果。
- `band/lines.csv` 逐曝光配对圆弧与附近法向夹角不超过 15° 的直线，反向法线先统一符号。按同节目、同圆弧角、同直线和同场地站位配对，站位用毫米量化。主机和端机各至少两次曝光，每个角度与直线组合至少三个公共站位。先在每次曝光算圆弧与直线的差，再按机位取中位数、做机位差，最后对站位取中位数。分别保留 2 米与 4 米的邻域，比较原始相机及联合机头试算。一条弧可以和两条线配对。此项测同向偏移，未据此平移图像。
- `parallel.csv` 使用靶心前后两米内、纵向站位相差小于半米的两侧纵线及与线法向夹角至多 45° 的外圈对径。逐曝光按标称圈径与线距的比例扣除线距误差。`orientation.csv` 要求单次曝光至少五组对径，地面上直径方向与视线夹角的余弦平方跨度至少 0.2。用稳健回归同时估计自由截距与该方向项，系数除以标称直径后用百分比表示。负值指沿视线量得的直径较短。弧段覆盖有限时，斜率含有外推。
- 机头诊断按机位对各节目现有参数施加共享增量，使用完整滚动快门模型的数值导数。每个采样曝光可独立调整摇、俯、对数焦距。用原始曲线支撑复制该曝光的样条，再作两次非线性投影校正与像素反投。读出时间固定。直线、围挡、广告提供拟合误差，圆弧仅约束投影位移。`with_circles` 额外使用圆弧误差。`separate` 放开节目间共享，`relaxed` 降低正则化和位移保护。`heads.csv` 使用 `ptz_bundle.head_scales` 的归一化单位。诊断阶段不输出这些局部 PTZ 作为节目轨迹。

## 争球线、靶心与连续 PTZ 联合试算

`--circle-from` 指向完成尺度诊断的上轮场地和相机。用单独目录保存联合试算。下例复现保守版。常规版取 `standard`，另设输出目录 `circles_1213a`，去掉第二组额外画面即可复现其对照页。

```powershell
$circleArgs = @(
  $bundleArgs[0..([array]::IndexOf($bundleArgs, "--out") - 1)]
  "--circle-from", "$qa/faceoff_1213e", "--circle-prior", "conservative"
  "--out", "$qa/circles_1213b", "--resume"
)
$examples = $addresses + @(
  "inga_gurgenidze_sp/824832", "inga_gurgenidze_sp/2398464", "jessica_jurka_sp/660224",
  "jessica_jurka_sp/2229504", "inga_gurgenidze_sp/1485824", "jessica_jurka_sp/666368"
)
$examples += @(
  "jessica_jurka_sp/1593344", "jessica_jurka_sp/2223616", "inga_gurgenidze_sp/825088",
  "jessica_jurka_sp/2132224", "inga_gurgenidze_sp/2401536", "jessica_jurka_sp/2339328",
  "jessica_jurka_sp/685312"
)
$circleViews = foreach ($address in $examples) { "--view", $address }
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment @circleArgs --workers 1 --stage normals
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment @circleArgs --workers 2 --stage all @circleViews
```

1. `normals` 逐镜校验上轮场地与摄像机、尺度报告、原始时钟及材料记录。七列变量依次为争球圈 X、Y、半径及靶心 X、Y、外圈半径、中圈半径，单位厘米。前靶心的横向位移通过差分行坐标表达，补偿后靶心及纵线锚点。连线等依赖原语随原生模型更新。旧场地增量、其他圆弧参数及内圈半径保持不变。原始观测、历史材料、补充竖边、背景运动和帧间约束照常入解。完整矩阵显存与主存开销较大，示例按镜头串行构建并逐镜保存索引，未归约的宽场地矩阵分批处理。
2. 额外双窗读数按曝光与轮廓分摊权重，去掉被靶圈覆盖的争球线、邻线干扰以及原本已改绑或降权的位置。靶圈补充权重乘以 `1 − 0.90 cos²θ`，θ 为半径与视线在冰面上的夹角。这个系数只用于补充项。原始行仍全量进入联合方程。两种先验共用相同矩阵、七列变量和限幅。`conservative` 加强场地、机头、连续 PTZ 和相邻区域的稳定约束，具体数值见 `fit.json`。先验与已保存的解不同会阻止复用该解。
3. `replay` 和 `compare` 使用实际曲线与连续相机逐曝光及逐区间复核。`faceoff.csv` 同时报告上轮、仅换场地和完整联合解。原始点与同源双窗分开统计。`paired_summary.csv` 用上轮固定地址比较跨机位差的绝对值中位数，`orientation.csv` 与 `parallel.csv` 用上轮直径和方向作为固定标尺，观测射线按各自相机重新反投。
4. `transfer/` 将圆弧几何变化投回其余已登记节目，保持原相机、原角度和原法线，用滚动快门投影计算同一点的法向像素残差。读点地址见 `scores.npz`，按节目与机位的分项见 `fixed_camera.csv`。两套拟合节目的导出包含完整场地、物理机头和连续 PTZ。`delta_cm` 的最后七列是 `circle_cm`，其前面三列为 `faceoff_cm`，均已计入 `scene_values`。


## 用直线独立测量局部纵横比例

接续同一输出的 `--stage circles`，沿用其中的争球线和靶圈，另指定一个对照靶。下面使用上文的 `$bundleArgs`，指定的两次曝光只影响审阅页选图。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment @bundleArgs --stage metric `
  --circle-control ice.F3 `
  --view inga_gurgenidze_sp/800256 --view jessica_jurka_sp/2132224
```

结果位于上例输出下的 `metric/step4/metric/F3/`。此阶段固定原生时钟、场地和连续相机，只做已拟合节目的局部诊断。原相机可能已利用过历史圆弧点。独立性限于本次新增测量，选区、材料搜索、遮挡和类别判别仍以既有投影为起点。四曝光步长用于复核，项目还原和联合求解的原始观测集合保持不变。

1. **采样。** 沿用同一批节目的源文件、相机、遮挡掩膜与整数 PTS。每镜从第一帧开始每四次曝光取一次两靶与争球线的可见窗口并集。圆弧每 3° 取样，直线按不超过 20 厘米的间距扫描两靶中点 19 米内的线段。保留原片剖面、失败状态、站位和哈希。只用双窗一致、未被靶圈覆盖、远离竞争线且法向放大率至少 0.16 像素/厘米的线心。排除距目标圆心 20 厘米内的贯穿线、斜线和孤立短段。单线至少三点，坐标跨度至少 35 厘米。
2. **直接从像素量比例。** 在 `plane.csv` 中，要求每个方向至少两条相距 3 米以上的直线。用原画像素与已知直线的关联估计平面单应矩阵，不提供沿线站位、相机矩阵、圆弧位置或对径误差。按线均衡、对像素法向残差稳健迭代。以读点重心对应的冰面位置为测量点，对单应矩阵求局部导数。此后才取机位地面视线及其垂线为纵、横方向，与滚动快门模型在同一点的导数比较。记录每米像素数、纵横比和相对变化。按图像位置排序交替分成两份复测，要求每线至少四点、两份导数的相对差谱范数不超过 2%、线残差绝对中位数不超过 2 像素。失败的可解帧仍保留。用原机投出的同批理想直线同法复测得到 `synthetic_pct`。仅对实测直线凸包内的目标点写 `plane_pixels.csv`。
3. **扩大可比较范围。** `coverage.csv` 逐曝光登记双向线和单帧可辨性。每个方向至少三个点后，以既有滚动快门、畸变和逐行射线反投到冰面。设观测位置为 x，参考位置为 o，单位米。拟合以厘米计的法向偏差 `nᵀ[t + D(x − o)]`，每次曝光消去独立平移 t。按节目与机位合并估计 D，依次限制为零、等比、视线与垂线双轴、完整二维矩阵。分线限权并按法向放大率与残差稳健加权。消去平移后的最弱方向跨度至少 0.45 米。另对两向各有相隔 3 米以上平行线、完整二维设计也达到跨度要求的曝光单独求双轴。该单帧估计仍使用原机反投，与像素单应法分列。正向尺度取 `(I − D/100)⁻¹` 作用于各单位向量后的长度。纵横比偏差取两长度之比减一。输出见 `scales.csv` 和 `transforms.csv`。冻结 `measured.json` 再打开圆弧误差作比较。
4. **配对。** `pairs.csv` 按节目和场地方向分组，争球线取单侧径向误差，靶圈取同一镜头同一整数 PTS 两侧的径向误差之和。各机位至少两次有效曝光，先取端机中位数减主机中位数，再在 `pairs_summary.csv` 分别报告绝对值和带符号中位数。每行模型共用有效地址。仅在 `pool` 比较平移、等比和双轴，`direct` 和 `affine` 的覆盖另列。`secondary.csv` 分开比较副机对主机和端机。`single.csv` 保留单侧结果。`same_angles.csv` 要求两靶都有相同节目与角度。其余两种检验将纵横轴改为场地轴，或把可用直线缩到各中心 9 米内独立拟合，见 `sensitivity.csv`、`same_rink.csv`、`same_near.csv`。每组均重新筛出共同支持。没有足够观测的行留空。
5. **同帧与外推。** `coincident.csv` 对两种材料再要求同帧同角度，用单侧或完整直径分别比较。`triples.csv` 要求三个轮廓同曝光各至少三个点，分别计算固定法线上的绝对像素误差中位数。`predictions.npz` 留存按原角度重投后的逐点位置、法线和误差，`archive.npz` 另存能回查的历史非固定读点。两者分开统计。`junctions.csv` 和 `segments.csv` 的交点与长度由可见线段推算，不再加入独立拟合。`corners.csv` 用广告两臂的原画剖面求交，维持原高度检验冰面水平修正的外推。`foot.csv` 使用历史围挡下沿滑动点，按法向近似平移至冰面。审阅页提供同一曝光的原图、完整轮廓基线和双轴试算。读点缺失的地方仍显示模型轮廓。


`plane.csv` 的 `lines` 记录参与测量的实际直线组合。`plane_support.csv` 对每次通过重复性检查的曝光，逐条分析线位影响。保持相同的测量位置、方向和原机比例，检查少一条线时是否仍能求出单应矩阵。`without_pct` 为重算的纵横比相对原机的百分比变化，`line_px` 为该线原像素到重算投影线的绝对距离中位数。缺少必要线距或矩阵退化时只记录 `solvable=0`。此项用于判断证据是否集中在少数直线组合，上述测量和相机参数始终保留全部原有观测。

## 低机位长焦下的冰线复测与联合求解

`ptz-experiment --stage grazing` 从 `--grazing` 指定的赛事配置加载机位、直线、靶圈、字幕范围、先验和复核窗口。运行前应已有同一输出目录的 line-controls 观测、遮挡、母版试算及其逐词跟踪结果。复核点位保存在 `review` 段，读取顺序在拟合之后，调整展示窗口不会更改拟合。下列命令在仓库根目录复用安卡拉数据盘上的已完成步骤。

```powershell
$env:PYTHONPATH='src;.'
$env:PYTHONIOENCODING='utf-8'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$e='events/ankara_2026'
$i="$e/programmes/inga_gurgenidze_sp"
$j="$e/programmes/jessica_jurka_sp"
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment `
    --spec "$e/ptz_experiment.json" `
    --grid "$i/grid_ice_1213.json" `
    --grid "$j/grid_ice_1213.json" `
    --joint-from "events/ankara_2026/qa/parallax_1213/lane" `
    --balance-from "events/ankara_2026/qa/joint_1213" `
    --shift-from "events/ankara_2026/qa/balance_1213" `
    --depth-from "events/ankara_2026/qa/shift_1213d" `
    --reconcile-from "events/ankara_2026/qa/depth_1213b" `
    --oblique-from "events/ankara_2026/qa/match_1213c" `
    --faceoff-from "events/ankara_2026/qa/oblique_1213d" `
    --faceoff ice.A1:centreline `
    --line-from "events/ankara_2026/qa/faceoff_1213e" `
    --line-controls "$e/ptz_line_controls.json" `
    --out "events/ankara_2026/qa/line_controls_1214" `
    --workers 4 `
    --resume `
    --stage grazing `
    --grazing "$e/ptz_grazing.json"
```

<a id="ptz-cache"></a>
### 投影导数缓存维护

沿用上面的命令至 `--resume`，去掉 `--grazing` 及配方路径，最后一行选以下操作。使用同一组输入和独占的实验目录，无需重拟合相机。

| 末行 | 行为 |
|---|---|
| `--stage cache-check --max-new-npz-gib 0` | 在内存复算，逐个比对原始 `files.json` 中的 SHA-256。已回收的组也可检查。 |
| `--stage cache-trim` | 逐组验证现存文件及复算字节。整组通过后先原子保存 `trimmed.json`，再核对每个原文件并移除可再生副本。 |
| `--stage cache-restore` | 从保留的读点、机位和场地输入恢复有回收记录的缺项。写回之前复核原摘要。 |

仅限该赛事 QA 下单个冰线实验中的 `dense` 和 `wider` 投影导数，包含原坐标系、`shared`、`metered/shared`、`unified/shared` 中已有完整清单的组。不同组独立处理，可重入。保留原清单、`native` 与 `neighbours` 全部原画剖面及读点、`heads`、各轮共同参数、历史重放和失败证据。普通冰线求解走到相应的导数阶段时也会根据记录补回。查看复核页或接续低位复核无须预先恢复全部导数。

原文件损坏、无记录缺失、依赖变化或复算摘要不符会报错。回收记录绑定原清单，不能作为忽略校验的开关。将来升级 NumPy、原生库或投影实现前，可先用原环境恢复需要跨版本保留的导数。目录占用盘点和 NTFS 透明压缩见[维护说明](../MAINTENANCE.md)。

### 测量及参数

- 在原生整数 PTS 上保留亮度平面，按固定横坐标分别积分三个不相交的 15 像素条带，避开选手和转播图层。沿预测轮廓在原图内找两侧梯度，画幅边界只移动搜索窗，缺少实测边缘时保留失败。直线取带心，靶圈外缘按远近弧配对。检查分条重复性、横向支持和邻帧复现。邻帧只参与筛选，不能替缺测曝光提供读点。原始剖面和测量状态分别在 `grazing/strips` 和 `grazing/measurements`。
- 在已有全部观测上追加按材料和曝光均衡的弱纹理约束。联合估计连续 PTZ 增量、机位与入瞳参数、共用冰面标线光学平面。附加分支用云台水平转角与对数焦距上的高斯基函数拟合等效投影中心高度修正，按相同母版机位参数共享。在控制点求值并沿用三次样条及逐行曝光时钟，同时约束背景运动和广告。等效响应可吸收多种误差，单凭这些图像无法把它解释为相机真实升降。冰面物理接触高度、围挡及标线平面内位置沿用母版。
- 从结果子目录的 `parameters` 配套加载场地与时间相机。下例 `folder` 为该目录的 Path，`work` 为相应节目的投影输入，`name` 采用清单中的节目相对路径。仅取 `ctrl` 和 `rig` 会遗漏附加相机响应。

```python
from rinkspace.review.ptz_line_audit import candidate_field, open_camera

camera, time_base, scene = open_camera(folder, name, full_scene=True)
field = candidate_field(work, scene)
```

### 验收

`relative.csv` 逐曝光、材料与分支记录相同横坐标处的实测 y 减投影 y，中位数为正表示模型偏高。另减同帧围挡上沿误差以检查景深差异。只对同时有读数的曝光计算相对偏差，超阈值且同向连续达规定长度才进入 `alerts.csv`，缺帧截断。工作版、母版、各组参数试算与候选使用同一批复测点。候选剩余段见 `remaining.csv`，对母版的镜头级原观测 P95 回退见 `regressions.csv`。在 `scores.csv` 中分开看原观测、追加测量与帧间误差。用 `intervals.csv` 区分背景跟踪和模型估计，用 `stability100.csv` 检查 100 毫秒广告文字相对位移。打开 `index.html` 切换原画、工作版、母版和候选。原始时间戳及图像校验见 `review.json` 和对应帧表。

### 复测宽色带、整词和共同标线参数

先执行上面的低机位长焦复测，保留候选目录。再次运行同一命令，把 `--grazing` 后的文件换成 `"$e/ptz_grazing_profile.json"`。配置中 `review.reference` 绑定上轮验收清单和相机摘要。输入不匹配时应更新实验绑定并重新求解。已有登记参数和工作版不会被改写。

- 补读沿斜线校正三个亮度条带，用两侧肩部定位宽色带中心，保留无效状态，去除原来已采样的同列。靶圈近弧和远弧分开统计。原始观测、旧复测和新增读数都参与求解。整词位置和相隔 100 毫秒的位移来自已有图像证据，按曝光限制总权重。验收复用这些曝光，不能据此推算未见节目的精度。
- 共享直线位置和倾斜用原生场地参数表达，中央标线只调倾斜。标线表观高度使用公共平面和以场地米为单位的平滑高斯插值。加载方式同上。标线反投影调用 `on_ice(..., plane=field.marking_plane)`，鞋刀接触仍使用物理冰面。不能将插值系数直接写成真实冰面高程。
- `changes.csv` 中的 `reference` 为上一轮，`candidate` 为本轮。原有 `scores.csv` 的 `parent` 仍是基础联合解。用两个候选各自的 `candidate` 列比较原观测。对原复测用 `relative.csv` 和 `alerts.csv`，对新增色带用 `bands.csv` 和 `band_alerts.csv`，分别按材料、分支、曝光排序，至少三列且上沿有效才比较。整词残差见 `words.csv`。在复核页勾选“显示实测点”可查原始观测中的疑似误配。
- `materials.csv` 用原始观测的材料标签汇总同一镜头里的多条路径。比较两轮的 P95、P99 和超过 8 像素的点数。`entered` 和 `recovered` 分别表示本轮新超过阈值及回到阈值以内的点数。`peak_pts` 指向该材料超阈点最多的原片曝光。点数会受到轮廓采样密度影响，判断整词位置时同时看 `words.csv` 和原画。

### 跨机位带心与旧材料复核

在前一节的结果上再次执行 `--stage grazing`，将配置换为 `--grazing "$e/ptz_grazing_cross.json"`。保留上轮目录及复测缓存。配置中的 `profile.recheck` 和 `review.reference` 都绑定上轮的相机与逐镜验收清单，前者约束取点，后者用于比较。输出仍在数据盘的 `grazing/<参数摘要>/`。用 `--resume` 复用已验签的求解与证据。正式登记和工作版独立保留。

- 同一条宽色带在各机位共用场地参数。从原片亮度剖面找两肩，保留原窄斜率读数。补读扩大斜率范围，失败列去除局部亮度趋势后重试。恢复列须通过遮挡、投影宽度、邻列和相邻原生曝光检查。每曝光把这些列汇总成带心与左右倾斜两项约束，按支持范围限制权重。复用旧列时，两项约束与原观测相关，点数不能相加当作独立证据。
- `cross_scores.csv` 汇总相同像素列在上轮与本轮的垂直绝对残差。`all` 包含 `narrow` 与 `recovered` 两个子集以及直接通过的新增斜列。`cross_frames.csv` 用实测减投影，向下为正。至少六列、跨度达到 600 像素才报告倾斜，取左右各约三成样本的中位残差之差，除以对应横向间距并折合每千像素。没有横向跨度的曝光保留空值。逐列边界及失败状态分别在 `cross/` 和 `inputs.json` 指向的 `../cross_view/` 目录。
- `recheck.csv` 对超过阈值的受保护冰面观测和配置指定的路径逐点查证。跨两个已有解核对有限线段、法向与候选间距，检查本帧和前后曝光的原画剖面及同帧邻点。只对通过的替代材料去重并加入有界复测项。原材料、权重、人工锁定和原片时钟保留。用 `candidate_raw` 与 `same_pixel_rival` 比较同一像素的材料解释，用 `reference_reread` 和 `candidate_reread` 比较同一复测点的相机投影。
- `flanks.csv` 仅记录同帧相邻带心夹住的成簇偏侧旧点。`rail_checks.csv` 记录贴近预测下沿且身份未决的点。左右各 60 像素内都有同帧围挡实测点才插值下沿。旧点在下沿上方 8 到下方 2 像素之间，且三个原生曝光都有黄色底条色度特征，才标为可疑。两种插值只用于排查。用 `index.html` 的“显示实测点”查看原读点、带心、已通过复核的替代位置和高出下沿的疑点。

#### 消除多条标线重合时的误认

启用 `profile.competition` 时，先按同一配置去掉这一项，得到仅比较指定直线的中间解。没有中间解时，拟合入口会先生成并核对它。正式复测再用该解逐曝光投影同一场地上的所有冰面路径。原观测表可能附有更多广告轮廓，核对的是所有冰面路径的编号和名称，以及相机、原片、观测和时钟的绑定。

在每个备选位置，计算到目标线和法向相符的其它有限路径的距离。若其它路径比目标更近，或差距不超过配置的像素余量，记为 `competing_ice`。去掉竞争点后再查同帧空间支持，失去支持的点记为 `lost_cluster`。两类都保留原读点，不加入替代项。看 `recheck.csv` 中的 `proposed`、`competing`、`proposed_distance`、`competing_distance` 可以还原具体分歧。只有 `stripe` 状态会进入去重，最终用于追加约束的行带 `used=1`。

在本轮七套节目上，额外检查了 `profile.competition.window` 设为 `[2500, 2050]` 的计算方式。它先在曝光中心的针孔相机下排除整段位于扩大视野同一侧的路径，再对保留的端点做原生逐行投影，跨过窗口的线段会保留。该窗口的两个值为相对主点的水平和垂直半宽，单位是像素。1,894 个备选点的去留与全路径计算逐点一致，最近竞争路径编号也一致。此次验收使用完整投影。后续可在新试算中启用窗口加速，这项设置包含在输入摘要内。


### 依据旧点的原画复核结果调整求解权重

沿用上一节的命令，把配置换为 `--grazing "$e/ptz_grazing_trust.json"`。本轮配置以 SHA-256 绑定上一轮配方，复用其镜头、原片时钟、观测和画廊样本。先保留上一轮已验签的求解目录作为唯一对照。求解输入只增加 `confidence` 及证据清单。新旧图像观测全部参与联合求解，验收时用同一批像素计算未加权误差。

- 源记录的权重、材料、像素、站位、复核历史保持原样。按源视频、时基、整数 PTS、原始行号、像素和路径对回求解器。固定站位、限域点、门控点、明确标有人工确认或保护的点保持原精度。旧批次的复核标记单独列出。仅凭残差大、投影在围挡上方或与其它材料竞争，均不降低精度。
- 每行只采用一项冲突证据。`stripe` 是三帧复测并排除其它路径竞争的异名点，`flank` 是偏在宽色带同一侧的点，`rail` 是同时有三帧黄色特征和同帧两侧围挡下沿实测的点。后两种只改变旧观测的影响，保留原材料。异名复测仍按原有流程去重。
- 系数乘在最小二乘的精度上。旧 Huber 项、额外的大残差保护项和限制相机移动的项同时缩减。保护项再乘以原权重平方与 1 的较小值，避免密集采样绕过原来的密度限制。系数是本次试验设置，不代表材料身份的概率。
- 启用 `paired_cap` 后，在已有偏侧点的曝光重新解码亮度，沿原始法线检查带宽和两个跳变。补充的偏侧点须与同帧已有证据的方向和宽度一致。该曝光至少有三处直接确认偏侧时，再查原靶圈外缘和中圈。两条边都要有清晰梯度、正确极性、相邻位置与独立可见的像素。只增加对应旧点的 Huber 项。增量合计不超过该曝光偏侧点释放的精度，单点相对增量受 `paired_cap` 限制。不跨曝光分配，不用插值补点。
- `weights.csv` 记录每条证据的原始身份、三项精度及原材料误差。`weight_shots.csv` 列出其余冰面点和全部未改变精度的点。`weight_pixels.csv` 保留沿法线复核的成功与失败记录，偏移沿朝向画面下方的法线为正。`recheck.csv` 和 `rail_checks.csv` 的 `selection_raw` 是筛查时的误差，`reference_raw` 来自实际对照相机。完整剖面位于 `inputs.json` 指向的 `../confidence/<摘要>/`。复核页勾选“显示实测点”，白圈表示降低精度，蓝圈表示有成对边缘支持的靶圈点。


## 同一曝光的带心、双边弧和广告

沿用上一节命令，把配置替换为 `--grazing "$e/ptz_grazing_arcs.json"`。配置继承旧点置信度配方，并绑定对照相机、全量复算记录和消元后的联合方程。重建时从同一个基础相机重新线性化，固定对照用于定位原画和约束围挡、广告旧边缘。登记参数、旧点权重和原片时钟均不改写。

- 按原片 PTS 和水平像素列，分别对外圈和中圈求滚动快门投影的近远交点。沿亮度剖面按暗带极性找四条边。每侧需要两条边、至少两条局部亮度剖面一致、邻列支持、带宽通过检查并避开遮挡。每侧独立保留失败原因。视角太斜、只见切点或另一侧交点在画外时，这条补测通道可能没有读数，原求解中的旧点照常保留。
- `arc_depth/<摘要>` 保存两侧独立的 `flags`。0 表示双边通过，1 为间距不足，2 为亮度支持不足，3 为带宽异常，4 为遮挡或字幕，5 为邻列不足。原片的三条亮度剖面、预测列、实际峰值和失败结果可按输入清单回溯。候选重放沿相同原片列重新求交，保留原分支。
- 同帧内先按四条边、色带中心和稳定整词分组。约束包括双边位置、同侧边宽、近远间距、各侧到带心和整词的竖向距离。额外整词项只在近弧、远弧、带心、稳定整词同时实测时启用。各点保留各自的滚动快门行时间。已有围挡和广告边缘在有弧线的曝光增加保护项，以对照解的线性预测为起点，按配方 `pull` 指定的比例向实测靠近。超大残差对该项的影响递减。
- 圆心、外半径与中圈半径沿原生场地参数求解，联动同心圆与相连线段。全部节目共享一套参数。冰面标记的显现高度与实体接触面分开。 `fixed_ring` 对照锁住新增的四个圆环自由度，重新优化其余量。 `reference` 为上一轮候选，`candidate` 为本轮完整候选。
- `arc_frames.csv` 记录有成对读数的曝光。竖向残差是实测 y 减投影 y，向下为正。每条边按列取中位数，每侧取其两条边的等权平均。带心和广告整词各取同帧中位数。`span` 是近减远，`stripe_gap` 和 `word_gap` 是带心和整词分别减去近远平均。`spread` 是远弧、近弧、带心和整词四个竖向残差的总体标准差，缺项留空。`arc_summary.csv` 按镜头、机位、节目和全片统计，`edge_p95` 覆盖所有成对边缘，`*_rms` 只统计四项齐全的相同曝光。另看 `cross_scores.csv`、`materials.csv` 和 `words.csv`，避免相对间距变好时漏掉整体偏移或单项回退。
- `index.html` 中带四项离散度的样本可切换原画、工作版、上轮和本轮。开启实测点后，粉色和蓝色分别表示远、近两侧双边，绿色表示整词中心，青色表示带心。曝光与帧间验收仍覆盖全片，缺少同帧四项的节目单列。

按 `arc_changes.csv` 从上向下复核同一曝光的回退。`growth` 是候选减对照的四项离散度，其它 `*_growth` 列按各自的绝对误差计算。正值为回退。生成对照前按节目、镜头、机位、整数 PTS 和时基校验三次重放的可见性，拒绝缺帧、重帧或不同的实测支持。

### 压条边界与成组广告安装

在 `ptz-experiment --stage grazing` 下用 `--grazing events/ankara_2026/ptz_grazing_cap.json`，其余参数沿用近远弧实验。配方锁定旧解和相机摘要。按以下顺序读结果。

1. `board.top` 沿围挡正面与顶面的交线。能看见顶面时，蓝色最先出现的位置可能在后沿。保留该轮廓，同时在三条原生亮度剖面上找蓝转白的正面下界，核对色度、极性和相邻剖面一致性。下界为实测，正面上界要用正面高度折算。高度和不确定度归赛事配方。误差用原画 y 减投影 y，正值表示投影偏高。
2. 用同一像素列下向内偏移与竖向偏移的投影导数比筛选能看到顶面的视角。再检查 px/cm 和条带宽度。大斜角下色轮廓不另加冰线相对约束，继承的原始点全部保持正权重。沿围挡按节目等票汇总，要求至少两套节目且严格多数一致。周期首尾连续，长缺口内衰减到零。修正只影响压条线，围挡底、广告锚点和接触面独立。按 `crown_columns.csv` 查同列误差。按 `crown_positions.csv` 查同一镜头同一围挡位置在边缘和中心的差值，每区至少两次观测。匹配数为零时不能据此标定畸变。
3. 先将安装增量锁零，重新优化连续相机和其余共享量。再释放同版广告的共同宽高，以及各自的沿围挡位置、高度、面内角。原生参数保存角点，数值线性化绕中心，整词及轮廓跟随同一安装。对每种边、内部笔画和整词分量限制预测均方根相对锁定解的增量。该约束作用于线性化的当前轮廓和稳定整词，最终还要用原生投影单列固定点、历史点和 P95。原始行、旧观测和失败记录保留。
4. `crown_scores.csv` 中 `reference` 为前一轮，`crown` 为锁定广告的本轮对照，`candidate` 为重新联合求解。尺寸与中心见 `installations.csv`，约束和两种增量见 `screen.json`。受限解与对应的未限制解共享锁定广告对照，由 `review.json` 的 `fixed_installation` 给出目录键和校验值。另看 `arc_summary.csv` 的四项同曝光结果、`cross_scores.csv` 的带心与倾斜、全片曝光和帧间核验。
5. 原画页对当前节目只需联合观测包的原始像素前缀。读取时校验包、父解、源片、网格、整数时钟、固定标记、材料修订前后身份和行序。拟合和原始采样仍使用各自的完整来源校验。复核页可切换原画、工作版、上轮和本轮，蓝色轮廓与蓝白下界分开展示。


## 单个靶圈与连续 PTZ 联合优化

用 [ptz_house.json](../events/ankara_2026/ptz_house.json) 指定同心的四条标线、共同场地摘要、各节目工作版与复测来源。复算已保存的候选时，在仓库根目录运行以下命令。

```powershell
$env:PYTHONPATH = "src;."
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -B -m rinkspace ptz-experiment `
  --spec events/ankara_2026/ptz_experiment.json `
  --house-fit events/ankara_2026/ptz_house.json `
  --out events/ankara_2026/qa/house_1214 `
  --stage replay --resume --workers 3 --max-new-npz-gib 0.1
```

首次完整运行改用新的数据盘 QA 子目录，指定 `--stage all` 并去掉 `--resume`。也可先执行 `normals`，再以 `--resume` 接续 `fit`、`replay`。读取工作版、几何和原片时核对摘要与原生整数时钟。复测复用 `previous` 指向的同源色带记录，缺失时逐曝光解码。人员遮罩采样稀疏时，用前后两次有效遮罩的并集。色带覆盖不足、低反差、触及拟合边界和去端点复测冲突都保留失败记录。

1. 四条边界共同移动，半径与连接线锁定。第三分量是标线在各自工作版之上的表观高度增量，单位同为厘米。逐行时间包含滚动快门。每镜只优化原三次样条上的低频增量，保留原机座、节点时钟、曝光间隔与剪辑边界。
2. 全部准入观测进入法方程。固定点使用二维残差，曲线使用法向，靶圈重投时约束在原弧支。原画重测的椭圆中心另加约束，宽度、半高和倾斜作为局部自由量。对 `programmes` 的各镜头消去局部 PTZ 增量后联解三个共同量，锁定共同量再更新所有镜头。列在 `registered` 的节目只参与相机求解及复核。七套均用于检查保护条件，不做统计留出。
3. 对同帧其他冰面、广告、围挡和全量观测的残差分布添加软约束。首次复投有回退时，在当前投影重新计算方向，比较两次结果的退化幅度并检查靶圈与整带中心。参数包保存在 `parameters`，按 `fit.json` 核对后用 `ptz_house_fit.load_trial` 成对读取几何与相机。
4. `shots.csv` 和 `groups.csv` 分开统计当前观测、旧档、色带与运动。分位数从逐行误差汇总。每次色带对照见 `ablation.csv`，`paint`、`ptz` 分别保留联合解中的一项改动，不重新拟合。横纵残差按原片观测减投影计算。`replay.npz` 保存逐曝光 P95、原生 PTS、背景运动支持数、中点及区间界。缺少背景点的间隔保留缺测。输出清单与摘要见 `summary.json`。


## 双边身份与极扁靶圈复核

[边界复测配置](../events/ankara_2026/ptz_house_edges.json) 沿用上轮的原始读数和几何，锁定 `edge_control.parent` 的成对参数摘要，为复测定位搜索区域。两次求解都从相同的原工作版或登记版出发。数据盘目录为 `events/ankara_2026/qa/house_pair_1214`。使用上一节的环境变量，在仓库根目录执行以下命令可复算已生成的结果。

```powershell
$common = @("ptz-experiment", "--spec", "events/ankara_2026/ptz_experiment.json",
  "--house-fit", "events/ankara_2026/ptz_house_edges.json",
  "--out", "events/ankara_2026/qa/house_pair_1214", "--workers", "3", "--max-new-npz-gib", "0.12")
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage replay --resume
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage compare --resume
```

从头运行请把 `--out` 改到新的数据盘 QA 目录，第一条命令用 `--stage all` 且去掉 `--resume`。第二条命令复用同一批法方程，打开全部节目的共同场地贡献，在 `all_programmes` 子目录保存另一组参数和结果。已有完整参数时，`compare` 只复投并复核。两套参数的原始观测、边缘复测和法方程共用父目录。不得把两组相机与场地交叉使用。

- **身份复核**只处理已有自动双边来源的四条圆边。每个源坐标在五列原生亮度上寻找具有对应明暗方向的梯度，要求同侧两边界配对、带宽及取点唯一性通过。原标签与最近交点的纵向距离至少 6 像素，原点距候选的实测峰小于 2 像素。临近重复点限制总权重。证据冲突又无法换边时保留原身份，误差乘数降到原来的 0.15。人工保护、固定点、门控点不变。
- **极扁色带**按投影半高除以半宽小于 0.05 选取。沿近水平切面分别拟合左右端点的明暗、位置及模糊。改变三个窗口宽度，并在上下各偏移 0.23 倍半高复查。两个错开切面与双端中心的差异都在 4.5 像素内才追加横向信息。缺测端点不外推，整带原始横向证据保留正权重，纵向分量沿用原权重。
- **联合优化与验收**同时检查原始标签和修订标签的靶圈残差。若旧点改善而修订点退化，追加修订标签的分位约束，重算同一条连续轨迹。最终保留原标签 `current`、同一批点修订后 `revised` 和整带、双端的各自评分。两组标签的样本不可相加。`edge_actions.csv` 可回查行号、源坐标、改判、降权与残差，`tips.csv` 含全部复测尝试。各镜 `*_edges.npz` 保存逐列判据与失败记录，`all_programmes/sensitivity.csv` 给出撤去单个节目贡献的参数敏感性。还原和验收使用全部准入观测。

### 相邻曝光互证和极扁靶圈端点约束

使用 `ptz_house_native.json` 复用上文的 `house_1214` 相机、色带与遮挡记录。以下命令复核已保存的参数。重新求解时改用新的输出目录，将第一条命令的 `--stage replay --resume` 改为 `--stage all`，等全部法方程生成后再运行第二条命令。旧版实验输入绑定了当时的源码摘要，保留原结果供比较。

```powershell
$common = @("ptz-experiment", "--spec", "events/ankara_2026/ptz_experiment.json",
  "--house-fit", "events/ankara_2026/ptz_house_native.json",
  "--out", "events/ankara_2026/qa/house_native_1214", "--workers", "3", "--max-new-npz-gib", "0.12")
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage replay --resume
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage compare --resume
```

- **复核边界身份**。只处理准入的自动双边观测。先检查原身份在扫描列是否存在交点。没有交点时保留原判，不能退回第一条外圈。以同一条圆弧的空间位置预测前后各两次原生曝光的采样位置，重新读原片亮度。偏移量相差不超过 1.75 像素、前后均有支持、明暗方向与带宽配对成立，才可用互证补充单帧判断。当前曝光仍需实测，原地址距其他冰面图案不超过 3 像素时禁止换边。
- **分开保存原观测和重读**。旧位置距任一圈边超过 5 像素，原身份在同一列的实测峰通过邻列、双边、前后曝光及沿弧位置检查时，可补充一条原画读数。新位置避开其他冰线，按同一帧、同一边界 3 像素去重，人工保护和门控的点不参与。新读数使用 0.65 的误差乘数，独立计入 `fresh/house`。旧点保留原坐标和正权重。查看 `edge_actions.csv` 的 `renewed_y`、`renewed_base`、`renewed_trial`，横坐标和原片 PTS 沿用该行记录。前后曝光只作互证。
- **极扁椭圆**。双端同帧稳定且仅有一个偏轴切面可用时，额外要求前后各有同一圈边的双端读数，中心偏差在 4.5 像素内。通过的记录归入 `witness_tips`，低于双偏轴检查通过时的最高权重。剩余缺少可靠双端的曝光按同一镜头、同一圆边匹配实测端点，每条最多配一次。左右端相隔最多 10 个原生时基步长，同侧最多 4 个，两次投影半宽相差不超过 4%，还要有共同偏轴切面的支持。
- **端点约束的含义**。用各自半宽归一化带符号的横向偏差。异侧求和、同侧求差，再乘半宽调和平均数的一半，消去短时间内共同的相对宽度误差。雅可比及精确复投都包含两次曝光各自的中心与半宽变化。`flat/cross_time` 衡量异侧端点的组合残差，`flat/same_side_motion` 只对相对运动敏感。两者都不补齐缺测端，也不作为新的单帧圆心。配对信息存于 `tips.csv` 的首条记录及 `*_edges.npz` 的 `links`，后者前两列索引 `original` 行，再依次为端点符号、两个归一化系数、中央与偏轴读数、权重。

- **亮度镜像复核**。启用 `edge_control.temporal` 时，七套 `compare` 在拟合结束后使用原片复核全部极扁椭圆。左右端围绕初始投影中心镜像配对，沿投影剪切方向取样，分别在 0.8、1.05、1.3 倍半高内纵向求均值。只在两端共用的可见列拟合各自的亮度斜坡，逐像素平移寻找剩余亮度曲线的最大相关。三个高度均须有足够对比与覆盖，相关系数超过 0.65，峰值远离搜索边界，三次中心读数极差不超过 6 像素。这项检查使用同一批原片，不采用整带拟合偏移或双端估计，也不回写相机。`all_programmes/mirror.csv` 保留每次尝试、三个高度的读数及原参数与七套参数的横差。无法可靠测量时横差为空。

### 原画色带、扫描重建与半径受控联解

使用 [ptz_house_print.json](../events/ankara_2026/ptz_house_print.json)。新配置的三组求解都使用七套节目全部准入观测。相机安装、时钟和其他材料的几何不变，R3 的共同位移、表观高度、半径增量和各镜连续 PTZ 一起求解。以下命令对已有结果重新验收，重跑求解需改用新的输出目录，第一条命令用 `--stage all` 且去掉 `--resume`。

```powershell
$common = @("ptz-experiment", "--spec", "events/ankara_2026/ptz_experiment.json",
  "--house-fit", "events/ankara_2026/ptz_house_print.json",
  "--out", "events/ankara_2026/qa/house_print_1214", "--workers", "4", "--max-new-npz-gib", "0.12")
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage replay --resume
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage compare --resume --house-radius center
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage compare --resume
```

- **原画复测**。沿用 `house_1214` 的原始整带地址，在原片整数像素上对椭圆覆盖区做水平数值积分和垂直高斯累积分布积分。内外两条边共同成像，局部冰面亮度斜坡与色带的对比度斜坡分开。恒定对比度与允许对比度变化两次测量使用相同像素。每次独立估计中心、两轴、剪切、开口比例与两个方向的有效模糊。开口使用相对两轴的共同增量，色带外界和开口的对比度可不同。有效模糊包含透过冰面的散射、运动和光学成像综合影响。
- **统计与权重**。`house_optics_1214/*_optics.npz` 缓存统计和失败记录，绑定代码摘要、原片、相机、遮挡、策略和整带地址。未命中缓存可直接从原片重算。数组 `variable` 和 `uniform` 的 0 至 14 列依次为 dx、dy、两轴相对变化、剪切、开口相对变化、水平与垂直模糊、冰面常数亮度和两个斜率、带与开口对比度、两个对比度斜率。第 15 列为亮度绝对残差中位数，随后是 15 个局部线性化误差估计、成功标记和迭代函数调用数。按收敛、对比度、误差及两轴变化筛选。新旧中心读数在原精度预算内合并，开口尺寸留作对照，不直接当作几何先验。额外的尺寸核查要求开口对比度至少为 6，开口参数局部标准误差小于 0.045，且避开缩小下限。
- **新扫描**。配置的 `rescan` 指定需重建原画观测的镜头。沿用 `house_native_1214/all_programmes` 的投影作搜索起点，独立构建跨弧扫描列，不从旧点复制坐标。只在开口两侧交点都不存在时配对同一圆的近远边。签名梯度、贴近其他材料、遮挡、前后曝光和重复位置分开检查。每曝光的新增总精度上限为 20 × 0.60²。将起点向上下各移动 2 像素只做复核。旧点、上轮补读与本轮扫描分组验收，扫描不替换旧点。
- **复投**。`*_scan.npz` 的 `direct_row` 索引展平的候选阵列，`direct_frame` 为镜内曝光序号，`pts` 由 `clock` 对应扫描过的镜内序号。`direct_uv` 为实际读点。`replay.npz` 中每镜 `scan_error` 三列依次为原参数、搜索起点和候选参数下的绝对残差。按同一行比较。`ablation.csv` 同时列出原始、新读、恒定对比度和原画对比度变化时的测量。`mirror.csv` 单独检验端部横差。
- **控制变量**。`delta_cm` 前三项为共同 X、Y、表观 Z 的厘米增量，后四项为 center、inner、middle、outer 的半径厘米增量。启用 `translation_control` 时父目录用全体节目的法方程固定半径解位移。`radii_center` 只开放第一条半径，`all_programmes` 放开全部半径。可重复传 `--house-radius` 指定子集。固定项在联合求解之前消去，之后逐镜重算 PTZ 和原画误差。各套场地和相机必须配套。

### 中央开口成对复测与成像对照

沿用上一节的 `$common`。确认根目录、`radii_center`、`all_programmes` 的参数和输入清单均在，原片、遮挡及整带成像缓存可读取。用统一入口复算，产物在原试验的 `aperture` 子目录。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage aperture --resume
```

- 按原片整数 PTS 检查每镜每次曝光。在内色带的横向半轴 ±30.6% 内，取 19 列，每列核对相邻五个位置。先在暗色带内部独立找由暗转亮、由亮转暗的两个梯度峰，要求外侧也能读到相反极性的两条边。保留亚像素峰值、亮度差、遮挡和失败信息。近邻检查用当前镜头前后各不超过两次曝光，只核对观测，不从相邻帧填入坐标。再排除两侧任一边距其他冰线不超过 2 像素的位置。
- `*_reads.npz` 中的 `clock` 是从零开始的镜内序号，`pts` 为对应原片时戳。`reads` 的末两维依次为开口上沿、开口下沿、红圈上沿、红圈下沿，以及 y、亮度差、梯度峰、有效标记。`*_guard.npz` 保存与其他冰线的距离和弧段初值。`*_direct.npz` 的同一批地址分别在现用、固定半径、只调整中央、四条半径全部放开四组参数下回放。误差取受同一弧段约束的二维像素距离。旧点、归档点和原有的校验结果继续保留。
- `*_check.npz` 用上下各移 2 像素的起点重读。`repeat` 是投影窗口对照，`anchored` 在每次独立读到的红圈外缘之间重新定位。要求两个起点、上下两侧都在初读 0.6 像素内，每次曝光至少三列成立。`verified.npz` 逐对保留这些读数，`names[shot_id]` 选镜头，`tb[shot_id]` 选时基，`row` 指向该镜 `*_direct.npz`。`side=0/1` 对应画面上沿与下沿。`uv` 是当帧实测，`pid` 和 `station` 是固定半径投影给出的材料和弧段初值。`fresh` 标明同一曝光内排除与已知中央地址及本次其他新地址相距不超过 3 像素的重复位置。分析上下沿时保持配对，统计增量时用 `fresh`。同帧读点有相关性。
- `coverage.csv` 区分候选、前后复现、材料排查、成对复测及去重。程序输出中 `verified_frames`、`verified`、`verified_new` 分别为最终曝光数、成对读点数和新增点数。`errors.csv` 的 `verified`、`upper`、`lower` 比较同一批稳定点。`exposures.csv` 汇总复读前的成对样本、红圈局部跨度、独立蓝圈跨度和有效模糊。相机、场地、旧观测权重保持原样。本阶段只在原片复投和拟合成像参数。
- 对同帧可独立测量的蓝色外圈，用原像素椭圆两轴除以当前固定半径方案的投影两轴，得到尺度。取蓝圈整带的等效模糊作为参考。在同一批原片像素上积分椭圆覆盖率，分别拟合中心偏移、背景亮度曲面和对比度变化。额外扩散的方差经局部尺度投影后与参考模糊方差相加。两者只能从合成模糊中共同约束，参考之外的增量无法唯一归因于冰层。横纵轴各自调整、平面背景、参考模糊乘 0.75 或 1.25 均为敏感性对照。
- `*_photo.npz` 的 `arms`、`columns` 注明试验与参数顺序。每格共同半径和扩散标准差均以登记开口半径为单位，`grid` 的末维为平均稳健亮度损失与收敛标志。每格重新估计位置与亮度项，保留失败记录。`optics.csv` 为各项单独放开的结果，`profile.csv` 给出 9 × 4 个共同取值的同像素比较，`programme_mean` 与 `shot_mean` 分别按节目和镜头等权。`sensitivity.csv` 另报稳定读点、左右都覆盖、网格全部收敛和严格光度筛选。严格组以单独放开半径时的收敛、对比度大于 6、绝对残差中位数小于对比度的 20%、半径比例局部标准误差小于 0.08、对比度斜率和半径未触限为准。

### 中央开口相对偏移、横向端点与连续相机联解

沿用上文 `ptz_house_print.json` 的 `$common` 和已完成的 `aperture`。先核对原始方程、源片、遮挡、读点、原片时基和程序版本的摘要。数据盘产物放在 `opening_joint`，两组相机与原登记分开。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage opening-joint --resume
```

- **纵向相对位置**。在同一原片列上分别取中央开口和红圈外缘的上下沿中点，扣除各自投影的中心和剪切，再求二者之差。图像向下为正。先按节目等权，用红圈上沿对比度、下沿亮度差与斜率之比、投影短半轴及机位估计偏移。再在同一镜头相距 3 到 9 次曝光内取至少三次实测的残差中位数，乘 0.85 加回。保留原始读点，只在新增观测的模型中扣除此偏移。`vertical_groups.csv` 的 `raw` 为直接差值，`other` 只用其他节目建立预测，`check` 另用本镜邻帧，`bias` 是全部节目参与的最终校正。前两种预测对照不改变联合求解的零留出设置。
- **横向端点**。重新解码符合条件的整数 PTS，在倾斜中线及上下四条平行线分别找两端的半亮位置。对原始亮度和扣除两侧亮度斜坡后的信号，均用两组明暗区间复核。需要同次曝光左右都可读，中心线上下和前后四次曝光内各有支持。单侧缺失时不补齐。根据横向过渡宽度和本次曝光的蓝圈竖向模糊，对椭圆卷积作积分并反解水平切点。改变模糊宽度 ±25% 并另用成对弦长估计竖向半轴。两种读法相差超过参考长半轴 10%、模型变化范围达到 16% 或恢复半径触限时取消该对约束。单一读法的误差尺度额外乘 1.45。`*_cuts.npz` 保留各次尝试与状态。`endpoints.csv` 的 `light_left/right` 是观测半亮位置，`tip_left/right` 是依赖模糊模型推算的横坐标，`sigma` 用于定权。
- **共同求解**。原始方程全量保留，新增上下沿按地址去重，对同列两点分解为弦长和中点，限制单次曝光总权重。横向利用 64 个曲线点计算左右支持位置及对场地和连续 PTZ 的导数。新增约束随相机和几何反复重算。固定安装参数和时钟，联合估计共同位置、表观高度、各镜相机和可选的中央半径。两组执行相同的相机保护和逐曝光、帧间验收。`control` 固定全部半径，`candidate` 只放开中央。其他半径与两类读数分别放开的试验只做方程敏感性分析，见 `iterations.csv`。
- **验收**。`opening.csv` 比较现用参数、上轮固定半径、上轮只放开中央、本轮对照、本轮候选。先看 `raw_upper/lower` 的原坐标投影距离和 `raw_new` 的去重结果，再看 `calibrated_*`。横向分别看 `visible` 与 `inferred` 的左右端、中点和半宽，单位为原片像素。`groups.csv`、`shots.csv`、`mirror.csv` 和 `replay.npz` 保留旧材料、整圈以及运动验收。恢复已有结果时校验输入及输出摘要，参数版本改变后使用独立输出目录。
- **逐曝光越界**。`support.csv` 按候选的最大二维误差排序。对每次有稳定上下沿的曝光，沿原投影闭合曲线采样，在两个水平极值处各用相邻三点作二次插值。左右界分别为 `left`、`right`。`outside` 统计原画横坐标超出投影范围的点，`outside8` 为水平越界量至少 8 像素的点。`ge8` 统计二维距离至少 8 像素的点，`outside_ge8` 为其中水平越界的点。`tips=0` 的曝光仍逐点验收。`support.json` 单独绑定联合求解摘要、复核代码和表格，原投影与原始证据保持不变。

### 单侧偏移和共同位置独立验收

沿用上文 `ptz_house_print.json` 的 `$common`。先完成 `opening-joint` 及其逐曝光越界检查，执行以下命令。数据盘产物位于 `opening_joint/separation`。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage house-separation --resume
```

- **原画横差**。`raw_rims.csv` 覆盖有成对上下沿的所有曝光。对红圈外缘和蓝色带内外缘分别沿剪切后的横截线读左右过渡，检查亮度、遮挡、极性、过渡宽度和单调性。在短半轴的 ±14%、±24%、±34%、±44% 处采样。单侧至少要有两对上下对称的读数，左右至少共用两组高度才计算中点。对称线用于抵消倾斜带来的差异。开口沿用原片双端亮度过半位置。各自扣除投影后取开口减红圈，向右为正，单位为原片像素。附近其他冰面和围挡广告的工作点按曲线法向做稳健平移估计，横向信息不足时留空。它们只提供同帧参照。
- **共同圆心检验**。`relative.csv` 按原片整数 PTS 记录成对读数。在实际连续投影下沿冰面 X、Y 方向各扰动 ±0.5 厘米，计算横向中点和同列竖向中点变化率。仅当两侧均可读时，反算表观偏心量。`transfer.csv` 同时列出同心、按节目等权取中位数的共同偏心、各机位单独估计后应用到另一机位的误差。用途是诊断能否跨机位共用，不回写圆心。
- **成像对照**。`ink.csv` 用红圈外缘过渡估计横向有效模糊，用蓝圈估计竖向有效模糊。复用圆盘积分，分离冰面亮度曲面、开口位置、大小和材料对比度。比较不放开与放开横向对比度梯度，并在有完整红圈参考时改动模糊宽度 ±25%，扫描登记半径的 70%、76%、84%、90%、100%。`good` 仅表示基本拟合质量。采用 `optical.csv` 的 `stable_photo` 比较稳定候选，排除梯度触限、未收敛或对梯度及模糊设定敏感的结果。
- **分轴测量**。`marginal.csv` 在开口周围取原画亮度，沿彼此正交的轴分别积分，拟合经单轴模糊的圆盘投影。竖轴考虑剪切和插值。检查两轴在上述模糊变化和缩小积分窗口时的稳定性。各 `*_radius` 均为相对登记开口半径的比例，乘 `summary.json` 的 `radius_cm` 得到表观厘米值。两种测量使用同一原片和红圈边缘，不能把样本数相加。模型中的模糊包括冰面、光学和运动等综合影响。
- **位置与相机**。四组均使用上一步的原始全量方程、去重新增点、横向推算和相机保护。原画复读用于核对相同曝光，不对同一像素重复加权。新增 `camera` 只调相机，`plane` 只放开平面位置与相机。两者在消元后的共同方程中先固定其余分量，再随形状与相机重新计算新增约束，逐镜恢复连续相机并检查原片和帧间。`native.csv` 对照现用参数、上述两组、上轮 `control`（位置及表观高度）和 `candidate`（另放开开口半径）。`red_midpoint` 为红圈横向中点，`light_midpoint` 仅统计此前纳入横向约束的开口双端。各组的 `ablation.csv` 在原有整带地址上分别只换场地、只换 PTZ 或同时更换。后者与单独重新求解相机分开报告。

### 局部原画保护和极扁色带复核

完成 `house-separation` 后沿用同一个数据目录、场地配置和节目池。结果写入数据盘 `opening_joint/separation/local`，不会回写当前相机和场地。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage house-local --resume
```

1. **同列原画读数**。保留已验证的开口与红圈切面。对同列的蓝带内外缘重新检查近、远弧的梯度方向、相邻列支持、色带宽度与遮挡。在实际横坐标处计算上下沿实测中点减去投影弦中点，向下为正。每种边界至少三列才取中位数。开口继续使用原有偏差校正项。红、蓝三类中点在共享位置求解中按同次曝光的有效类别数分摊一份额外权重。
2. **端机双端检查**。全镜扫描外缘长半轴至少 125 px、短半轴至少 6 px 且轴比在配置限制内的画面。两端必须同时位于画内，避开人物、字幕和遮挡。独立估计两侧位置、亮度、对比度梯度、竖向位置和模糊。宽窗取半长轴的 ±20%，窄窗取 ±14%。对比固定与放开对比度梯度的结果，要求附近有至少四次测量支持。仅把双端中点用于横向约束，保留各自宽度、失败和未使用记录。镜像亮度只作对照。更宽的镜像窗口另记遮挡。
3. **联解与局部保护**。沿用全部工作与历史方程、开口配对观测、原始整数 PTS 和连续 PTZ 样条。在消元后只放开两个平面方向和表观高度，四个半径冻结。先得到带原有保护的相机，再按 16 次曝光、步长 8 次分窗。窗口至少五个有效读数，统计每次绝对误差增量的中位数。试验触发量为纵向 0.50 px、端机横向 2 px。触发后在连续控制量上做局部修正，约束全镜材料分位数及相同窗口内的冰线、围挡、广告和近竖直边。候选须通过完整重投影检查，窗口内中位数与 P95 相对工作版和本轮修正前两者较大值的额外增长不超过 0.35 px。实际值与工作版的差异在 `anchors.csv` 中单独可查。触发量和保护量只用于本试验。
4. **同曝光分区检查**。在双端可测的原片上，使用同一模糊圆盘模型和固定初值，分别读取整带、横向半径 84% 以内、78% 以外及 76% 以内的区域。后两组取样互不相交。再按内外缘共用、分别使用横向对比度梯度两种设定估计相对横移。相对位移来自亮度拟合，不能单凭一段画面解释为印刷偏心。比较的各项读数相关，样本数分开报告。

`columns.csv` 和 `caps.csv` 分别保存纵向与横向读数。横向 `status` 从 0 到 3 分别表示缺少遮挡信息、窗口受遮挡、双端未通过、双端可测。`use` 单独标记横向准入。`windows.csv` 记录每种读数在各窗的变化，`proposals.csv` 记录试算与选择，`opening.csv` 保留原画与校正后开口误差。`profiles.csv` 和 `profiles.json` 单独记录分区检验。`joint` 包含同场地相机、全部观测回放和帧间验收。`--resume` 会核对输入、读数、参数与回放文件摘要。


### 蓝带内外沿独立测量和跨机位预测

完成 `house-local` 后沿用上文的 `$common`。运行时核对原片时钟、场地、遮挡、工作相机及上一步的局部检查和分区亮度结果。输出位于数据盘 `opening_joint/separation/local/blue`。本阶段仅测量并比较相对形状，维持全部工作相机和原有观测权重。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage house-blue --resume
```

1. **主机与副机读数**。以当前相机筛选外缘入画、垂向跨度至少 25 像素的曝光。蓝带内、外沿各取 81 列，按进入和离开深色带的梯度方向寻找上下弦交点，拒绝遮挡、半亮度不一致和相邻列支持不足的读数。一列需同时有上下沿。用半弦长平方的二次项和中点的一次项分别拟合两个椭圆。检查短半轴至少 18 像素，每条边界有至少 45 列，拟合误差 P90 小于 1.65 像素。改用半亮度或将横向覆盖从 94% 缩至 84% 时，相对中心两分量与半径变化均须小于 2 厘米。原始列、掩膜状态、各级失败和原生整数 PTS 可在 `*_rims.npz`、`main.csv`、`secondary.csv` 中追溯。
2. **相对量**。假设共同参考外沿为圆，消去公共平移、双轴尺度与剪切。按原始行曝光时刻投影平面 X、Y 和半径扰动，反算内沿相对偏移。分别保留两轴的半径估计和逐次均值。先取节目内中位数，再取节目间中位数，见 `*_estimate.csv`。副机独立统计。把同时可测的内外沿按现有光学标记平面反投影，以 +X 到 +Y 的方向每 15° 统计带宽。同一方位每套至少三次、至少三套才进入两阶谐波拟合。缺测留空。方位预测将谐波轮廓投影为椭圆近似，包含未直接观测方位的推算。
3. **同像素比较**。端机复用上一步全部双端可测曝光，副机复用全部准入曝光。主机几何使用全部准入曝光，额外的亮度比较按每 16 次曝光一组取有效列较多、尾差较小的一次。对比现用形状、只改内沿中心、只改带宽、同时改变、按方位改变五组。每组以同一批未遮挡亮度像素拟合公共位置、尺度、倾斜、背景、蓝带、邻近红圈和双轴模糊。每次先取像素损失 `hypot(亮度差, 1.75) − 1.75` 的平均，再对两组都成功的曝光求平均。负的相对变化表示改善，单位为百分比。结果见 `comparison.csv` 和 `projection.csv`。亮度模型的位移仅为图像估计，不能直接换算成印刷偏心或冰层散射。
4. **敏感性**。自由拟合额外放开内沿相对横移、纵移与尺度。另测忽略红圈、竖向模糊上下改变 25%，以及端机错开取样列、横向模糊增大到 1.5 倍且不超过外半长轴的 19%、分区亮度等变体。分区亮度在背景和蓝带对比度中分别增加左右平滑过渡与横向二次项，固定几何比较使用相应的同类基准。`synthetic` 使用主机预测几何合成亮度后省去红圈反算，仅供检验串色偏差。各次尝试和状态见 `*_light.json`。只比较成功的成对观测。`projection_check.csv` 比较同节目、半亮度和缩短覆盖的预测，并用每圈 1,536 个投影点的左右极值复查椭圆中心。
5. **外沿位置**。`outer_check.csv` 以镜头、镜内索引和原片 PTS 关联原有双端、端部共同拟合与四组放开内沿后的外沿横移。向右为正。仅六种绝对误差都严格改善或都严格退化时，记录一致方向。独立检查沿用双端准入和整窗无遮挡，六值极差须在 `max(2 px, 0.008 × 外半长轴)` 以内，另统计其 1.5 倍。镜内前后六次范围含自身至少四次支持。两档结果用于辨别样本选择偏差，均不改写求解权重。


### 端机周边材料与原画互配

完成 `house-blue` 后仍使用同一组 `$common` 参数。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage house-anchors --resume
```

结果位于数据盘 `opening_joint/separation/local/anchors`。本阶段是逐曝光的相机敏感性试算，只读工作相机和上轮联解，不生成逐帧替换参数。原片和原有观测保留，重建的零留出设置不变。所有关联按镜头、镜内索引、原片整数 PTS 核对。

1. **相机依据**。对上轮双端可测曝光，重用原始观测包、历史观测与所属几何。剔除目标自身、目标矩形附近的观测、固定点和推算点后建立旁证。保持原始物理站位和工作版法线，通过原生逐行投影迭代估计局部 pan、tilt、log(f) 偏差。每次均匀偏移整条样条后只在该曝光评估，保持原运动。各次估计不能拼成新相机。原始法线误差以既有权重平方和 2 px 稳健尺度计算。保留仅当前观测、只用冰面、只用围挡及广告、原片梯度或暗带支持、按材料平衡及直接竖边替代广告的对照。后者沿单条竖边采九处、每处三行，至少三处一致且跨度达到 20 px 才使用。原片梯度只确认附近有信号，不能确认材料身份。
2. **投影比较**。`exposures.csv` 区分上一轮只更换场地、只更换 PTZ 和同时变化的横移。`sensitivity.csv` 在同一局部相机上分别投影两种场地位置。横移向右为正，角度和焦距增量仅供复算。以无遮挡曝光数较多的两组不同机位参数交叉检验，另分开试算安装参数、镜头参数和读出时间。按参考镜头的实际焦段标注 `overlap`。混合参数仅作敏感性试验。`gain` 为按当前稳健权固定、全部法向观测各有最多 1 px 扰动时，横向预测的一阶最坏变化量。病态情形仍可能数值收敛。`material.csv` 比较只用冰面时临时撤去单种材料前后的横移，保留对广告的影响和失败状态。
3. **图案互配**。从双端曝光最多的镜头，以外半长轴居中的曝光，在周边围挡表面查找离目标视线较近的至多四块广告。对每块用清晰可见范围内投影尺度居中的原片作为零点，按场地同一位置采样，互相关原画和水平平滑对照均至少 0.82 才比较。用逐行投影的横摇导数比折算外沿的共同图像平移，再以每次投影的半长轴折算成厘米。`wall.csv` 和 `relative.csv` 保留参考 PTS、图案位移、局部相机、关闭读出及机位互换的结果。相对量只能在同一参考图下比较。
4. **左右端单独检查**。取上述可见广告中相对目标最近的一块，按该广告对齐原片，在工作版外沿的归一化局部坐标中互配真实亮度。定位窗口未使用拟合的外沿横移。两端正反相关均至少 0.80，往返位移之和绝对值各不超过 3 cm。原窗、窄窗和水平模糊三种读法均通过，且左右平移差均在 3 cm 内，才标记 `rigid3`，另列差值放宽至 5 cm 的 `rigid5`。这些是诊断容差。配对共享原片，不按独立曝光重复计权。详见 `pairs.csv`。
5. **判定范围**。`evidence.csv` 优先记录整窗是否清楚、原双端是否已有邻帧支持、六种外沿读法是否齐全。主试算至少有两个法线横分量绝对值达到 0.6 的观测，且 `gain` 小于两种位置的投影间距。比较每种外沿读法在全部周边材料、围挡和广告、原片支持、材料平衡及焦段内机位互换下的绝对误差。每种相机固定后比较两套位置，方向全部一致才判定偏好。图案互配另列，不将这些方向直接转成求解权重。`summary.json` 记录输入与输出摘要、机位来源和计数。


### 端机周边读点、横向可靠性与共同步长

在已核验的 `house-anchors` 后按顺序运行，复用本节的 `@common`。结果在数据盘的 `opening_joint/separation` 下。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage house-support --resume
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage house-step --resume
```

**原片与权重。** `house-support` 对外圈初筛产生的全部端机曝光解码原片，包含双端复测失败的曝光。仅重估目标及邻域之外的当前直接冰面读数，保留历史包、固定点、推断点和原始读点。每个位置沿投影法线采 33 个亮度值，切向取中央和两侧各 3 px。直线要求暗带两侧都有斜率和亮度差，中外圈用投影圆心确定内外方向并检查极性。中央与至少一条邻线应支持同一读法。遮挡、贴边、太弱或方向不符均保留失败记录。一次过检只表明原片有相应的明暗结构。

对这批法向观测，在原求解的稳健精度上，未通过复核的点保留四分之一精度。按镜头、曝光、物理路径建组。直线共享法向误差，圆弧共享按投影半径导数缩放的误差。令 W 为对角精度，S 为各组响应，组内均方根为 1。用 2 px 标准差的零均值先验消去共同误差，等效精度为 `W − WS (SᵀWS + I/4)⁻¹ SᵀW`。只在原周边材料块中增减差量。所有原始行仍以正精度参与求解。复测没有作为第二份独立观测加入。查 `support/profiles.npz` 的原始行号、整数 PTS、法线、读点、投影误差、响应和信号。信号四列为可见、复核通过、相对原点的法向偏移、斜率。`offset` 是消去的组误差估计，验收不扣除该值。

**横向分级。** `support/horizontal.csv` 沿用原双端准入、整窗无遮挡及六种读法。取 `t = max(2 px, 0.008 × 水平半轴)`。要求六种读法极差不超过 1.5t，周边至少两个法线横分量绝对值达到 0.6 的观测，最坏一阶增益不超过 2t。匹配须通过前述 `rigid3`，且原窗位移与多种读法预测相差不超过 3 cm。镜内相隔 2 至 8 次曝光，至少 3 个不同配对对象才标为相对可靠。另有至少 3 个来自其它节目的配对对象才允许按原精度约束共同位置。区分配对数量和独立节目数量。分级完全不读取新旧几何的胜负。

未获绝对支持时引入半长轴 3% 的位置不确定度。相对可靠的一段共用一个归一化偏差，保留差分精度。其余读数各自保留有限精度。端机旧扁椭圆横向中心及异侧组合也增大不确定度，同侧运动量与纵向分量维持原状。局部修复仅把通过绝对检查的双端读数用作横向强目标。以上数值为本轮试验设置。全部原窗口仍用于验收。

**共同调整和复核。** `support/joint` 为固定四条半径的全步联解。若红带、蓝带内外沿的窗口绝对误差增量中位数超过 0.5 px，或原双端、整窗六种读法中点超过 2 px，`house-step` 对场地位移和全部样条系数增量施加同一比例。按超限窗口中最严的容差与投影位移绝对中位数之比缩小，向下取整到 1/64，再用原片时钟逐窗重投影。窗口长 16 次曝光，步进 8 次，至少 5 个有效位置。中央开口单独报告。对仍有材料 P95 回升的镜头，固定场地再次求解连续 PTZ。依次检查整步、半步、四分之一步、八分之一步。仅接受各原始材料组和修订标签 P95 均未上升、无窗口超限、背景光流与帧间指标 P95 较缩步版分别增加不超过 0.02 和 0.005 px 的提案。

最终试验结果在 `guarded`。查看 `steps.csv`、`refit.csv`、`windows.csv` 和 `joint/summary.json`。两阶段均校验父级输入、样条、原片时钟、原片观测及回放总量。受检文件改动会中止恢复。联解和回放零留出，均不改赛事或节目登记。


## 同曝光冰面深度与机位交叉检验

在 `house-step` 之后，使用上文的 `@common` 和同一父目录运行以下命令。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace @common --stage house-depth --resume
```

路径配置由赛事的 `ptz_ice_depth.json` 给出。按顺序指定两组靶圈、以待查横线开头的一组横线，以及邻线。结果在 `opening_joint/separation/depth`。恢复时核对试验输入、场地、原片、原生时钟、读点来源、前一阶段相机、代码和产物摘要。固定工作版几何与相机建立诊断基准，试算只构造隔离的投影路径和相机副本。没有重新求解整套节目。前一阶段全片和帧间回放见 `guarded`。

**原片复测。** 遍历全时钟。取两靶中圈、外圈及第一条横线有直接工作读点的曝光，再并入任一受测横线投影有足够可见长度的曝光。用原片整数 PTS 对齐。直接点排除固定站位、已标记的推断点、交点和歧义，按三剖面、圈边极性及双边暗谷复测。每个镜头的 `native/*.npz` 保存曝光序号和 PTS、原始行索引及行号、失败状态、复测相对位移。状态 0、1、2 依次为不可用、可检查但未通过、通过。原始工作读点仍在原包。

横线独立取 39 个等距站位，亮度沿法线取 ±34 px，三条相距 3 px 的平行剖面，遮挡或越界不采。只在 ±20 px 内找暗带，比较 8 和 12 px 背景窗口以及两侧最大斜率的中点，三者与带心差须不超过 1.5 px。要求多站位一致，遇到另一条更近且在半带宽或 3 px 内的冰面路径，记为冲突，不把点改派给它。每帧每条线至少 5 个干净位置。横线测试只使用独立复测，避免把原点与复测重复计入。查看 `grid_probe.csv`、`stripe.csv`、`stations.csv`。画面 y 向下为正。线位符号按场地平面法向绝对值较大的坐标分量为正，表观高度向上为正。

**区分场地形状和高度。** 在原站位和原生逐行投影下构造法向雅可比。每个靶圈独立拟合 XY 和中、外半径增量，半径导数只取平面分量。直线保留独立法向平移与端点差。另设高度列，单位 mm。原精度除以每镜每组点数的平方根，独立复测横线点取单位权重。用 2 px 稳健尺度消去各组平面参数，估计共同高度。对照不同镜头权重、前一阶段相机、统一绝对光学平面以及只用非冰面直接点微调三轴 PTZ 的方案。默认增量相对于各节目现用的标线光学平面。高度和镜头或平面位置可能高度相关，`estimates.csv` 的 `info` 是消除平面自由度后保留的高度曲率比例。接近零时应避免据其估计真实深度。

- `planar` 固定高度，`two_rings` 取两圈合算高度，`with_lines` 加入距离同帧受测靶心 2.2 m 至配置上限的线段，`separate` 每类单独拟合高度。每种方案都重新估计平面形状。共同高度应用到各线时仍让它们自行调平移和倾斜。首条横线覆盖所有有效位置，其余线限于邻域。
- `comparison.csv` 给出一阶结果。采用 `reprojection.csv` 判断靶圈和横线的实际效果，按原生滚动快门投影、同一批原片位置、原分支站位再优化，保留逐镜头、机位和节目误差。仅测试这些路径，不将试算改动写回相连几何。
- `paired.csv` 和 `same.csv` 在同镜同 PTS 要求每处至少三个有效位置且高度响应绝对值 ≥ 0.03 px/mm。按原位、仅平面试算、各自试算三种情况比较，后两者只扣平面项。`vertical.csv` 另要求法向 y 分量绝对值 ≥ 0.75。分别估计每处上下偏移 y、有效比例 k 和表观高度 z。比较 |y₁ − y₂| 与 (|y₁ − k₁z₂| + |y₂ − k₂z₁|)/2。相邻曝光共享画面内容，按镜分组解释。
- `mount_pairs.csv` 用两种机位同时估计横线位移、倾斜及高度，按镜均衡，检查第三种视角的方向。此项诊断不改变节目联解的样本。`stripe_controls.csv` 是横线与其它材料在相同曝光的上下偏移。
- `optics.csv` 逐项取消逐行读出、随变焦的入瞳位移、Brown 畸变，另试绕镜轴旋转 0.001 rad、机位抬高 1 cm、焦距纵横比的对数增加 0.01。每项在原 PTZ 雅可比上用该曝光的围挡和广告重新估计三轴微调。只比较同时有足够非冰面约束的结果。横向运动取相邻实际曝光同一站位的投影差。
- `transfer.csv` 对机位高度和焦距纵横比分开试算。以横线每次曝光的上下偏移中位数为目标，各镜等权估计机位系数。将系数实际代入物理相机，再按围挡和广告局部定向，检查同帧其它标线。比较必须取各方案共同可用的曝光。材料行记录有符号 y 偏移的中位数，非冰面行记录绝对法向残差中位数。缺乏独立支撑时留空或记 NaN。


## lane1 交点与同帧深度复测 · house-corners

沿用已经完成 `house-depth` 的实验目录，使用相同的 `--spec`、`--house-fit`、`--out`，指定 `--stage house-corners --resume`。从赛事的 `ptz_ice_corners.json` 读取原片摘要、整数原片时钟、初始朝向、机位参考、广告路径顺序、人工保守遮挡框和回放窗口。窗口须与各节目原片范围以及彼此互斥。先验视角由回放代理图检索得到，重跑从登记窗口开始，按原片 PTS 逐帧解码。未获重复曝光证明的回放保留各自整数 PTS。不要按帧数赋予一段广告连拍更高的场地权重。

产物在 `opening_joint/separation/corners/result`。第一次运行先核对原片与上游摘要，生成 `observations.json` 及 `verification/summary.json`。重跑核验绑定的代码、输入和产物。组装过程如下。

1. 从上游 `optics.csv` 读取各镜有独立横线支持的 PTS，在原生时钟和既有遮挡框下再读。新增回放在围挡附近用光流估初值，只用广告外廓估计连续 PTZ。按登记顺序使用四条矩形边、盾形外廓和两条圆形外廓。逐行读出随参考物理机位带入。要求每帧至少 120 条印刷法向读数、横向跨度至少 700 px、绝对法向残差中位数 ≤ 2 px。无支撑帧留在表中，`supported=0`。各段的压缩文件保存原 PTS、物理参数、控制点、非冰面剖面位置和读数。
2. 以横线两端为原点，在相连纵线上取 X 差 −3.95 至 −1.15 m 与 +1.15 至 +5.85 m 两段，避开 F1 和 B1。近侧纵线沿图像行横扫，远侧纵线和横线沿列纵扫。三种肩距分别检查带心、两侧亮度、跨度和遮挡，保留失败分段。将各侧偏移换成图像纵向距离，两侧差不超过 3 px，且前后读数夹住交点、夹角有足够区分度才求交。交点来自实测条带的局部直线推断。交点四周 36 px 须在画内且无遮挡。原始测点与推断交点分开计数。
3. 用 F1、F2 上下外沿相反方向的亮度梯度估竖直中点位移，减弱对称色带厚度影响。B1 按横向八段独立量取。对通过检查的横线半段，先在相同像素列分别内插远处和近处的上下偏差，再按行位置内插到横线。两次都要有两侧实测，禁止外推。远处可以由一个靶圈内的多段支撑，`both=1` 表示 F1、F2 同时通过。横线不参与预测。像素向下为正，`relative` 为实测减预测。`plane_*` 是改用整圈和 B1 左右半段的敏感性对照，允许有限外推，`plane_inside` 区分范围，只用严格内插结果试算。
4. `frames.csv` 保留每次检查，`paired` 要求两端和 B1 同时通过。`readings.csv` 记录分段、交点、导数和局部相对偏移。`references.csv` 记录内插支点。`verification/rigs.csv` 更换同机位的登记物理参数并重新用广告定向，只在相同 PTS、相同半段均通过时比较读数。回放的拟合参数只作观测辅助。
5. 局部比较按镜等权，试算 X 平移、两端 X 差、相对表观高度。连续 PTZ 对照复用全部节目观测的法方程、原有正则与相同的相机步长，固定 R3，恢复横线的场地列及其与 PTZ 的交叉项。分别对照工作版、固定场地只动 PTZ、指定局部试算值联动 PTZ、共同估计三项及 PTZ。新增局部相对读数只约束共同项，以镜为单位计权。保留加入前的 `native` 和加入后的 `joint`，识别旧观测占优。只在内存中扰动横线路径，试算没有回写连接端点或实体接触面。
6. `verification/cases.csv` 记录相对偏移的一阶预测，`replay.csv` 在原时钟对相同站位做实际滚动快门投影，沿原法向计残差，`mad` 为绝对残差中位数。`clock.csv` 每曝光及相邻中点检查一处邻近可投影站位的位移，`peaks.csv` 给出原始峰值和对照退步点。`conflicts.csv` 单列绝对残差超过 10 px 的 B1 旧读点，检测是否落进投影围挡面，以及 3 px 内有无其它候选冰线。两项是风险信号，原读点、归属、权重全部保留。


## 旧观测归属与快速变焦的同步读数

沿用 `house-corners` 的 `--spec`、`--house-fit`、`--out` 和 `--resume`。先执行 `--stage house-identity`，再执行 `--stage house-zoom`。两步共用 `opening_joint/separation`。第一次写入需要保留上游原画检查与法方程。重跑核对登记、原片、校验摘要和时钟。运行时可用 `--max-new-npz-gib 0.12` 限制当次 NPZ 增量。

**复核和复算**

- `identity/pool` 分开处理当前版和旧档版。只对可滑动的直接冰面观测提名其它路径。法向距离至少 9 px 的读点和上阶段指定行进入排查。用工作相机及固定场地的 PTZ 对照检查，保留原始行地址、候选路径、次近距离、站位、权重及两次围挡命中。既有原片、复核标志与人工锁定不改动。
- `identity/profiles` 对疑点按原材料与候选材料的走向取样，测量两侧 24、60、120 px 处和紧邻曝光的相同站位。遮挡和缺测分开存。色带需双侧明暗边，外圈和中圈分别按向内的亮度变化验边。原位置另有独立色带、同一批读点沿不同斜率分离、候选走向明显连续等情况可判混读。新绑定只允许同为直线带心、原片和相邻曝光通过、唯一且不重复的目标。保留 UV、整数 PTS 和原始行号。旧复核中只有 `review_stripe_pair` 和 `review_verified_stripe` 两个机器标志可重判。保留其它复核及人工确认。离投影围挡内部两侧均有 5 px 余量、两种相机均命中的点另记。B1、B2 有独立宽窗口搜索用于保护真实偏差。
- `house-zoom` 首先对深色靶圈带内的旧直线点复查。反投影到印刷面后，在对应传感器列及横向 ±7、±14 px 读取同一分支的一对异号边缘，要求宽度、极性、左右一致性通过，且观测在两条实测边之间并离边有余量。原曝光与至少一次紧邻曝光都须通过。保留每次测量在 `zoom/annuli`。本步不把带心改作边缘。
- 最终使用 `zoom/decisions.csv` 和 `zoom/annular.csv`。前者列出所有改动行和上阶段指定行，后者保留环带复查前的判定。`rebind` 以目标站位重建约束，`off_ice` 与 `mixed` 停用。`unresolved` 仅发现竞争路径，沿用旧准入，在变焦诊断中避开。停用行仍有原片记录。每次从包含当前版、旧档版和既有环带补测的完整法方程出发，按原始权重移除发生变化的贡献，再加入新绑定。相机增量的信赖约束、正则及时间基一致。只有发生变动的镜头另存对照与修正控制点。工作参数没有回写。
- `zoom/shots.csv` 给出每个曝光和帧间中点各一处邻近站位的投影变化上限。`replay.csv` 对工作版、固定场地 PTZ 对照与修正输入分别投影同一批 R3、F2、B1 和横线原画观测，停用点也保留在这组对照里。重建使用全部有效观测，原片验证没有人为留出。

**同步诊断**

- 每镜单独在源时基上求 pan、tilt 和 log f 的变化率。按 |d log f / dt| ≥ 0.6/s 划分快速变焦，< 0.08/s 仅表示焦距近稳。每个快速变焦或指定疑点前后各扩 1 s，在镜头边界截断。窗口仅用于补测和诊断。原片读取 `direct` 沿原法向检查局部边缘，`wide` 在每 32 px 一列的 19 px 宽亮度剖面上以三种肩距搜索 B1、B2。全部有效列和失败标志存入 `zoom/native`。
- `signals.csv` 以同镜同曝光的非冰面直读点重估三项 PTZ 偏移，保存原工作版、重算以及重定位后的纵向偏差。向下为正。以 |ny| ≥ 0.8 避开不稳定换算。每种材料至少 4 个一致读数且跨度 ≥ 72 px，宽搜索至少 6 列且跨度 ≥ 384 px。一致比例 ≥ 65%。诊断汇总要求围挡与广告分别至少 3 和 6 个纵向支持，宽搜索近邻路径冲突比例 ≤ 20%。
- `depths.csv` 按曝光去重，同一材料优先宽搜索。只比较光轴方向距离至少相差 6 m 的最近和最远两种冰面材料。距离用赛事工作尺度。`base` 取重定位后的近处偏差减远处偏差。`matched.csv` 在同镜同线中按焦距配对反向或慢速变焦，要求至少 5 个相同画面列，列跨度 ≥ 96 px。每种配对内每帧只用一次。`strong=0` 表示至少一侧未通过全部独立支持条件。
- `compare.csv` 每曝光每种测量方式取绝对偏差中位数，逐方案与可用的相同曝光配对，另报缺失及按镜头改善数。统一时移、冰面相对时移、焦距分量和角运动分量取 +5 ms 灵敏度。逐行读出增加 5 ms，另试只改变焦距的行时刻。入瞳扰动按变焦速度每 1/s 加 5 cm。每次用相同非冰面观测重定位。统一时移先抵消 PTZ 可吸收的共同运动。原片 PTS 始终不移动。
- `fits.csv` 在同镜同一对材料里扣除时间中位数后，等镜头总权重做稳健一阶回归。要求至少 5 次曝光、包含快速变焦、焦距变化率跨度 ≥ 0.3/s。各系数是模型灵敏度试算，未写入机位。


### 固定场地位置的边缘与运动复核

`ptz-experiment --stage house-edge-motion` 沿用 `house-zoom` 的实验目录、`--spec`、`--house-fit`、`--resume` 和存储上限选项。前置材料和变焦结果的摘要、源码和原始读数须能通过校验。新数据位于 `opening_joint/separation/edge_motion`。这一阶段只做诊断，节目沿用完整拟合的原工作相机，原片时基、观测准入和控制点不变。输出正方向为原画向下，单位 px。

- `native` 保存各镜原片靶圈外沿、同色带另一侧的边缘、投影、路径参数、尝试与失败计数。每个传感器列需通过相邻五条剖面的极性、宽度、对比度和遮挡检查。外沿与配对边的偏差相差至多 2.5 px。读边局部搜索范围约 ±5.7 px，超范围的失败不能当作零偏差。直线宽搜索沿用 `zoom/native`。离其他路径小于 6 px 或中心偏差绝对值超过 20 px 的候选保留在 `sites` 的 `audit` 数组里，跳过这次比较。
- `ice.csv` 按原片 PTS、路径和靶圈分支分组。线取至少 6 列、跨度至少 384 px，弧取至少 4 列、跨度至少 96 px。中位数 ±3 px 内至少占 65%。`exposures.csv` 的 `supported` 要求围挡、广告各至少 3、6 个纵向内点，两者各自横跨至少 96 px，绝对中位差至多 3 px，组间中位数差至多 5 px。纵向参考为两组中位数的均值。`full_pair` 来自上阶段完整 PTZ 重定位的双景深记录。新增纵向观测单记，可与之前的曝光按镜头和 PTS 去重。
- `depths.csv` 在同一曝光选取光轴距离相差至少 6 m 的最远和最近两种材料，按近减远报告。`columns.csv` 要求同一对材料至少 4 组直接读数，横坐标差 ≤ 1 px，跨度 ≥ 96 px，逐列距离差也须 ≥ 6 m。`bands_arcs.csv` 另对所有满足同列条件的直线与靶圈分支按直线减圆弧比较。两条环带边缘分别检查其他路径距离，均 ≥ 6 px 的列才用于 `outer`、`mate` 和两边均值 `average`。保留 `unfiltered`、竞争路径及筛选失败。每曝光可含两侧圆弧，统计曝光数须去重。
- `sites` 记录在相同实体位置比较用的插值。直线路径参数间隔 1/250，圆弧间隔 1/100 周，分别按每次曝光的具体位置投影。同一分支上两侧原始列间距 ≤ 64 px，路径参数间距分别 ≤ 0.025 和 0.05，残差差值 ≤ 2.5 px。只插值残差，保留两侧原始行号和系数，不外推。`recheck.csv` 复查此前的同列配对是否覆盖同一实体区间。
- `matches.csv` 先按机位、材料、分支和实体位置相交，焦距比 ≤ 1.05。至少 4 个共同位置，且两帧分别至少有 4 个不同的实测列，重叠横向跨度 ≥ 96 px。同一类别和范围内每曝光至多使用一次。按焦距与角速度差排序，不用偏差大小选对。`raw` 为第一帧减第二帧，`adjusted` 再扣除各自的纵向参考。反向变焦先拉远后推近，两侧 |d log f / dt| 均 ≥ 0.6/s。`reverse_close` 和快速对近稳的 `speed_close` 逐位置限制横向差 ≤ 192 px、纵向差 ≤ 108 px，后者近稳端 ≤ 0.1/s。`edge` 比较距画面中心横向 ≥ 720 px 和 ≤ 480 px 的同一位置，限制纵向差 ≤ 108 px、横摇速度差 ≤ 0.1 rad/s。`pan` 要求横摇速度差 ≥ 0.15 rad/s，位置要求同 `reverse_close`。两项均限制俯仰速度差 ≤ 0.08 rad/s 和对数焦距变化率差 ≤ 0.15/s。
- `profiles.csv` 对旧反向配对和同镜快速对近稳、反向配对的直线补测高斯暗带，背景亮度可有线性斜率。要求两边各能看到至少 2.5 个标准差和足够对比度。两种算法共用原画，不能重复计数。
- `models.csv` 在每镜、每实体位置内扣除各自时间中位数。至少 5 次曝光，含快速变焦，横向跨度 ≥ 240 px 或对数焦距变化率跨度 ≥ 0.3/s。镜头等权，镜内按曝光均分，曝光内再按站位均分。稳健回归的径向项单位为 +0.001，时间项单位为 +5 ms。读出项重新做隐式行投影。`programmes.csv` 的 `transfer` 另用其他节目的诊断系数检查移用效果，节目相机本身始终用全部有效观测。报表汇总的是站位的动态偏差，不能替代绝对投影误差。
- 赛事 `ptz_edge_motion.json` 给出全场原片新窗口、两端印刷图案、初值和遮挡框。剔除七套节目及此前回放窗口，核对源哈希、时基和每个整数 PTS。仅以遮挡外的印刷边缘重新定位，要求每曝光至少 120 个支持、跨度 ≥ 700 px、绝对偏差中位数 ≤ 2 px。连续 7 帧均通过才用局部斜率估计速度。回放的纵向参考只取印刷，要求内点至少 6 个、跨度 ≥ 384 px。原始读数和失败记录保留在 `broadcast`，不参与七套节目诊断系数估计。


## 同列双弧与邻线的投影尺度

`ptz-experiment --stage house-arc-scale` 沿用 `house-edge-motion` 的实验目录和参数。赛事 `ptz_arc_scale.json` 给出两个靶圈、横向色带和交叉线。入口校验先前材料判读、回放重定位、原片和工作相机。节目逐镜使用当前标线光学平面，独立回放按原重定位绑定的参考机位取平面。结果在 `opening_joint/separation/arc_scale`，复跑时逐项检查 `summary.json` 的输入和输出摘要。

### 取样和口径

- `coverage.csv` 先按投影可见性选取曝光。节目按本片时基解码，回放沿用只靠广告定位通过的曝光。投影均按原片整数 PTS、原始传感器坐标和隐式行时刻计算。照片读数减投影，向下为正。快速拉远取 d log f / dt ≤ −0.6/s。回放在相邻 7 个原片时刻都获支持时才报告速度。
- `native` 和 `broadcast` 保存 16 px 间距的原画列和失败计数。靶圈从外部向内采样，异号梯度对初始化两个独立阶跃的位置，搜索半宽 14 px。联合估计两边、模糊、亮度斜率、交叉线和下一段油墨。保留关闭交叉项的复算及单独的外沿梯度读法。排除竞争路径、遮挡和不可分的重叠。横线用宽搜索加高斯暗带复核，要求两侧都有可见背景。`fit` 和 `stripe` 保留通过和失败的拟合。
- `rays` 保存观测的原行号、路径站位、法向、光轴深度和相机响应。按每侧偏差中位数 ±3 px 的一致比例 ≥60% 选列，弧至少 4 列横跨 64 px，横线至少 6 列横跨 160 px。再按纵向法向分量绝对值 ≥0.8 重查支持。弧间距比较取上下弧相同的列，外沿、中间边界分别计算。上下弧的平均残差记为中点偏差，下弧减上弧记为间距偏差。这里测到的是该列的弦长变化。两边都远离交叉线的列用于复算，`isolated` 进一步要求上下弧都没有激活交叉线拟合。
- `exposures.csv` 保留每次曝光和未通过的空项。`support.csv` 的 `double` 是双圈，`stripe` 是第一圈与带心，`triple` 是三者同帧。这三项允许不同材料落在不同横坐标。`columns.csv` 另要求第一圈的上下弧和带心同列，至少 4 列横跨 64 px。用带心减弧中点的偏差除以两者带符号的投影距离，逐列得到相对纵向尺度，距离绝对值须 ≥20 px 且同号。再将这个尺度作用到弧间距，比较 `size` 和 `scaled`。线位、印刷和相机误差都可能进入这一比值。`wall_delta` 扣去围挡与广告单独估计的 PTZ 响应，只计解稳定的曝光。

### 参数对照

- `trials.csv` 用围挡与印刷的三自由度 PTZ 消去相机扰动在墙面上的影响。工作投影和用墙面修正的投影分别检验位置、半径、带心与倾斜、机位高度、纵横比、入瞳及随焦距的高度项。几何扰动按 cm，纵横比按 0.001，入瞳按 10 cm，变焦高度系数乘 log(f/8000)。镜头等权，镜内曝光等权，曝光内材料等权。线性响应仅作诊断。
- `chords.csv` 只用有墙面支持的节目同列弧间距求第一圈两条半径的共同增量。镜头等权，再按曝光和列均分。回放不参与共同增量估计。`exact.csv` 用真实闭合曲线重新投影，`before/after` 固定工作相机，`control/refit` 各自做一次连续 PTZ 线性化求解后以完整相机模型验算。比较限于相同可见列，失去交点的列在 `support.csv` 的 `lost` 单列。回放只做前一组。P95 为绝对像素误差的第 95 百分位。
- 两个 PTZ 试算都从原法方程恢复已有材料判读，核对先前的修订控制点，保留全部已准入的原始与历史观测。只重建受半径影响的两条路径的贡献。新增原画读数每曝光每种材料的权重平方和为 1，复核读法不重复计入。`clock.csv` 检查每个曝光及同镜每个中点的投影变化。`normals.csv` 在同一法向比较新旧材料残差。`sides.csv` 对历史横向法向分量绝对值 ≥0.8 的点在原读点处检查遮挡和明暗极性，保存 25 个亮度值。相应梯度峰须落在 ±3 px 内，峰强 ≥0.55，亮度阶差 ≥4。局部有边缘仍可能读到相邻图案，此项仅做复核，不据此自动改绑。


## 副机跨镜头复测与靶圈收口 · house-convergence

从 `house-arc-scale` 继续，用同一条 `ptz-experiment` 命令设置 `--stage house-convergence --resume`。赛事目录的 `ptz_convergence.json` 指定机位、匹配范围、最少曝光数和参数试算范围。输出放在同一数据盘的 `opening_joint/separation/convergence`。重跑时核对上一阶段的观测、相机法方程、原画读数、代码和当前产物摘要。此入口只写试验目录。

### 跨镜头读数

- 坐标均为原片像素，时间取节目自己的整数 PTS。冰面误差为观测减投影，向下为正。`gap` 用同一横坐标处的带心减第一圈上下弧中点，中点来自外沿和中间边界共四个读数。`gap2` 对第二圈做同样的事。每次曝光至少 4 列、横跨 64 px，投影距离须同号且绝对值不小于 20 px。`relative` 比较同一曝光内两圈的纵向残差中位数，允许它们位于画面的不同侧。
- `support.csv` 保留无匹配的镜头组合。`matches.csv` 将不同镜头按焦距比、画面列、中点纵坐标和五个标线位置分别配对。位置取工作模型在印刷平面上的水平坐标。候选只看这些量，先按距离贪心分配列，再按列数和距离选择曝光。每两个镜头之内，曝光及列各用一次。两组阈值分别运行，结果有重叠。全场回放使用原有印刷定位相机，不参与参数估计。
- 锁定第一圈和带心配对的曝光后，再在另一侧独立匹配第二圈的四个弧点。`left_columns/right_columns` 与 `left_opposite/right_opposite` 给出直接复读的横坐标。`matched_first/second/line` 是同材料跨镜头的残差差，左镜头减右镜头，先逐列作差再取中位数。`between_houses` 是前两项之差。`raw_delta` 用原工作相机。`control` 等列均使用对应试算的连续 PTZ。
- 围挡与广告各自匹配同一实体位置的上、下边。围挡复用蓝色压条及底沿的原画检测器。广告沿法线读三条 41 px 的亮度剖面，要求明暗方向正确、峰显著且三条读数极差小于 2.25 px。每曝光至少三个位置才报高度和中点。跨镜头的 `rail_stations/panel_stations` 另外要求两镜头都有同一个安装位置的读数，记录实际交集数量。
- `inclination.csv` 用围挡上下边独立检查横向倾斜。至少 5 个完整位置，至少 3 对位置的水平距离达到 500 px。上下沿各自取残差斜率的中位数，再乘两圈的横坐标差。比较实际两圈残差差与该预测。此处只检验把墙面斜率直接用于冰面会怎样。俯仰、几何、取边和镜头因素都可能贡献斜率。

### 连续 PTZ 和全镜头复核

- `control` 还原前一阶段的材料处理、全部原始及历史观测和新增冰面读数。各镜头保留原绑定的标线深度。重建观测对安装参数与连续 PTZ 的交叉项，沿用原有轮廓、平滑和信赖约束的 PTZ 矩阵。既有轮廓项未重算对安装参数的交叉导数。变动参数依次是竖直高度、沿光轴的入瞳位置、对数纵横比、世界 X 位置，单位为 cm、cm、0.001、cm。单次线性化求 PTZ 响应后，以每组实际相机参数重新投影。此处检验局部变化。
- `height` 仅按同列间距估计各镜头高度变化。`pooled` 对支持足够的镜头拟合同一组增量，施加于指定机位全部镜头。`joint` 对支持足够的镜头逐个估计四个量。`guarded` 在逐镜头试算时还约束副机全镜头上其他原画读数及原始墙面点的最差 5% 平均绝对残差。该约束在局部线性模型中施加，最终还需查看完整投影的 P95、尾部均值与逐曝光变化。联合试算按镜头平衡，使用弧中点、弧间距、带心、围挡与广告高度及中点，避免再把派生的间距重复加权。
- `exposures.csv` 记录逐曝光结果。`metrics.csv` 中的 `first_edge/second_edge/stripe` 为所有准入冰面点的竖直误差，包含可用的单支。`native_*` 为指定机位全镜头的既有原画复读法向误差，`source_rail/source_print` 为当前版围挡与广告的原始法向误差，固定点取二维距离。按节目汇总这三类全镜头复核时只计指定机位。各组均以相同的有效读数比较。`clock.csv` 给出参数、原始行数、各组曝光及中点投影探针相对对照的最大位移。若某个试算在极端列失去交点，剔除相应的同列双弧组后对比，`lost` 按被排除的读数行数计。

### 侧向收口

- 每一端单独判定。对中间亮区反转极性。在半宽的 80%、84%、88%、92%、96% 处读上下梯度和弦长，另在 108%、115% 检查外侧。至少三列须有上下极性相反、随靠近端点而合拢的边界。垂直读数确定横切位置，沿端点的内外方向另取三条剖面，检查唯一半高过渡。两侧都可见时，`diameters.csv` 的 `apparent` 为亮度半高定义的表观直径。它会受散射、取样宽度和模糊影响。
- `cap` 还要求局部二维模糊积分拟合通过三种窗口或亮度模型、端点位置稳定、与横切一致。单侧横坐标残差向外为正，使用原生滚动快门投影重新搜索极值。`resized` 在相同对照 PTZ 下只改变上阶段的两条半径，`equivalent_cm` 用多加 1 cm 的极值响应换算。`coverage.csv` 区分出画、遮挡或缺掩码、可采样。`tips.csv` 中状态 0 通过，4 为拟合不可靠，5 为窗口敏感，6 为合拢证据不足，7 为外侧不干净，8 为横切不一致。保留失败剖面，未将表观直径或单侧候选写回印刷参数。


## 同位置的冰线斜率、广告与围挡高度 · house-transverse

从 `house-convergence` 继续，沿用原有规格、`--house-fit` 和数据盘输出根，运行 `ptz-experiment` 时加 `--stage house-transverse --resume`。赛事目录的 `ptz_transverse.json` 给出最低重叠曝光数、参数正则尺度和增量上限。输入机位和跨镜头匹配沿用上一阶段。输出位于 `opening_joint/separation/transverse`。入口检查上游摘要、配置与代码，并对本阶段的七张表、原片剖面及响应文件核对 SHA-256。试算不写回节目绑定。

### 横向、景深与取边的分离

- `exposures.csv` 从原生 PTS 重读带心周围 57 行、横向 7 列的 YUV 剖面，先排除遮挡，再取横向中位数。亮度轻微平滑，按两肩连线扣除背景，要求暗带只有一对足够清晰的半高过渡。两侧中点与上一阶段带心的差记为 `check_dy`。在同一组通过的列上对比原带心间距 `gap_reference` 和半高间距 `gap_repeat`。复测与原读数共享画面，拟合时只取一种间距。
- 每曝光至少 8 个合格带心，其中至少 5 个与围挡上下沿的成对位置横坐标相差不超过 24 px。用横向间隔至少 500 px 的点对取斜率中位数，至少 3 对。带心、上下沿平均残差和两者之差分别见 `band_slope`、`wall_slope`、`slope_difference`。斜率单位为每 1000 px 水平距离上的垂直像素差，残差取原画减投影，向下为正。
- `revisits.csv` 在同一镜头内匹配同一段冰线，较大焦距不超过较小焦距的 1.05 倍，画面平移至少 250 px。两次均覆盖至少 500 px、至少 8 个共同位置。第一次位置由工作模型映射，第二次只在间距不超过 32 px 的相邻已验证列之间插值。按列数和位移优先配对，曝光不复用。表中给出原片起止 PTS、后一次减前一次的残差和斜率变化。
- `pairs.csv` 固定上一阶段的跨镜头配对。先按同材料同位置作左镜头减右镜头，再比较两圈的中点残差差 `relative` 和同列带心减第一圈中点 `gap`。只在双方均通过半高检查的列上比较 `old_same` 和 `repeat_same`。宽松与严格两组有重叠。

### 同一块广告的高度与竖边

- `heights.csv` 取广告上下读数沿围挡周长的中点，在同一实体位置投影上、下压条，另读短剖面。每次比较至少 3 个位置。`whole` 为全画面围挡高度残差，`local` 与 `panel` 在相同位置统计。`relative_scale_px` 扣除按投影高度比例推算的广告残差。用三档取边比例 0.40、0.49、0.60 的共同位置检查方向，分别标记稳定同向、稳定反向、对阈值敏感和位置不足。保留单阈值对比与失败数量。
- `uprights.csv` 只复读已登记的广告外竖边。沿高度布置 17 条水平剖面，由暗到亮向外找边，排除遮挡、弱边和有竞争亮边的剖面。剔除偏离直线超过 1.5 px 的点后仍须至少 9 条、覆盖 70 px。斜率为自上向下每 1000 px 的水平残差变化，向右为正。`common/narrow/wide` 在相同支持上比较梯度与两种半高窗口。`upright_span` 是斜率乘实际可见高度，单位 px。

### 相机试算与复核

- `control` 沿用上轮重新求得的连续 PTZ。按原材料身份与权重恢复交叉项，先重现上轮控制点。半径与标线平面固定。为高度、入瞳、对数纵横比、世界 X 以外的四个量追加响应，依次为绕光轴旋转（mrad）、读出时间（ms）、切向畸变 p1、p2（各按 0.001 计）。旋转相机基底时同步变换本地向量，保持入瞳轨迹。沿用轮廓、平滑和信赖项的 PTZ 矩阵，未追加轮廓对安装参数的交叉导数。
- 仅对指定机位且同列间距曝光数足够的镜头逐镜头试算。`band_roll/wall_roll` 分别只按同范围带心或围挡斜率调横滚，斜率测量不足时保持原值。`pose` 估计前五个量，`timed` 增加读出时间，`joint` 同时估计八个量。`no_upright` 去掉新增竖边跨度项，保留全部原始 PTZ 行。每曝光等权，再按可用测量平分，采用平滑鲁棒损失。`guarded` 还限制该镜头各材料最差 5% 绝对误差的均值，迭代时重选尾部。此限制施加在局部线性模型上，最终 P95 仍需核对。
- `metrics.csv` 按全体、参与调整的镜头、节目、机位和目标机位各镜头统计。试算使用局部连续 PTZ 响应，最终用滚动快门相机重新投影、求同列交点，按各组共同有效行比较。`clock.csv` 保留各镜头增量、失交行数、原始曝光及相邻曝光中点处的探针最大位移。中点是模型检查，原片实测均保留整数 PTS。


## 弯角广告外框、版内图形与接缝 · house-panel

在 `house-transverse` 的规格、`--house-fit` 和数据盘输出根上，运行 `ptz-experiment` 时用 `--stage house-panel --resume`。赛事目录的 `ptz_panel_shape.json` 给出目标实例、共模板对照、邻板、字组、独立检查轮廓和候选接缝的搜索位置。诊断只写入 `opening_joint/separation/panel`。原始压缩剖面在 `native`，复跑核对上游试验、代码、配置、测量表和压缩剖面的 SHA-256。

### 观测与对照

- 先按节目工作相机筛选每个原生曝光。任一外竖边中间 80% 的可见高度至少 70 px，剖面范围在画内，即进入搜索。目标实例全取，对照实例按每侧每个连续可见段等间隔抽取，取并集。实际拟合相机、冰面和模板均保持固定。`coverage.csv` 保留全部镜头，含未看到面板的镜头。遮挡、弱边或缺掩码的样本不填零。
- `edges.csv` 逐曝光保留各组的有效搜索数、过渡数与最终支持数。每个外竖边、二维码外框竖边布置 17 个位置，上下边各 31 个。每处在原生 Y 上取 5 条相邻的 65 px 剖面，使用同一滚动快门投影的局部切向。外竖边另在 U 平面按 4:2:0 像素中心约定反极性独立寻峰。竞争边拒绝，亮度和色度在共同有效位置比较。二维码只读白外框。
- 大图形外轮廓仅作跨实例倾斜对照。赛事配置中的位置与斜率只确定剖面搜索方向和范围，斜边自带的倾斜通过两份印刷之间的差来消除。接缝搜索位置取自围挡展开图，取白底暗槽。跨印刷的缝在广告外的上、下白边各读五个位置，须各有至少三个通过。印刷内部不计作接缝证据。白板上单独的接缝用连续剖面。外轮廓、接缝、邻板均不参与估计安装量。
- 取间隔至少为可用跨度 48% 的所有点对斜率的中位数，剔除偏离拟合直线超过 1.5 px 的读数，重查跨度与读数数量。外竖边至少 9 个位置、70 px。横边至少 10 个、140 px。内部竖边和图形至少 8 个、36 px。接缝至少 6 个、54 px。`slope` 为连续 PTZ 对照的残差斜率，`registered` 为节目工作相机的斜率。竖边从上至下，原画相对投影向右偏为正，单位 px/1000 px。横边从左至右，向下为正。`full_mm` 是利用局部投影导数换算、按全版高度或宽度外推的等效值。接缝参照围挡铅直线，广告边参照已登记的对应边。
- `letters.csv` 用现有字形外缘与内孔光栅化模板，原片上重定位整组大字，要求无遮挡、字高至少 14 px、相关系数至少 0.68、次峰差至少 0.10、局部二维映射条件数不超过 6。用投影雅可比将平移换算至围挡展开面。`pairs.csv` 只在相同镜头、面板和 PTS 内比较，后一项减前一项。字组的 `mm` 是两个中心的水平残差差，竖边的 `mm` 是全高等效值的差。
- `matched.csv` 在同一机位类别下按局部水平、垂直像素尺度比均不超过 1.25、带符号水平速度差不超过 5 px/曝光做贪心匹配。每项特征内不复用曝光，不使用误差大小决定匹配。查看同一模板的两份安装时仍要考虑观察方位不同。
- `clips.csv` 和 `broadcast.csv` 补充已定位的全场回放窗口。核对原片、原生时基、排除范围与既有相机，按整数 PTS 解码原画亮度，沿用各窗口掩码。回放只作复核，未计入七套节目的试算。

### 假设检验

- `control` 为既有投影。`rigid` 由四条外边共同估计在围挡展开面上的平移与平面内转角，各镜头的各条边分别按有效曝光平衡。摘要中前两项为向右、向下平移的毫米数，第三项除以板高得到转角的弧度值。其余试算仅从左右外边取各镜头全高等效值的中位数，再在镜头间取中位数。
- `uniform` 以两侧均值施加共同水平剪切，`taper` 在左右外边之间线性过渡。`local` 把两侧不同的剪切量在内部白框两竖边之间插值，区间外各保持一侧值。`depth` 用同一过渡范围，位移改沿围挡法向，幅值由各侧观测按法向响应换算。后四种都固定面板中高位置。过渡范围是待检验的假设，不能从此反推接缝的实际宽度。
- `metrics.csv` 给出绝对中位数与 P95。`registered_*` 和 `source_*` 分别用工作相机与上阶段连续 PTZ 对照相机复投目标实例的当前版全部原始行，保持材料身份和路径位置，固定点取二维距离，滑动点取原法向误差。`cut_*` 在新增剖面上复投，`drift_*` 为每曝光的水平残差斜率乘实际可见高度，单位 px。它只反映上下端错位，整边平移需同时看点误差。`clock.csv` 逐镜头检查全部曝光和镜头内中点，记录九个面板探针中有投影落在画内的时刻数及最大位移。中点只作模型检查。未改共同几何、节目绑定与原始读点。


## 广告接缝、取边与连续 PTZ 联合试算 · house-panel-joint

入口沿用 `ptz-experiment`。在 `house-panel` 已完成的工作目录执行 `--stage house-panel-joint --resume`。赛事的接缝索引、实测剖面高度、过渡半宽及正则尺度在 `ptz_panel_join.json`。只写入数据盘的 `opening_joint/separation/joint_panel/`。复用上一阶段的候选窗口、材料和原片摘要，复跑先校验已有的上游记录、当前实现和各结果散列。

### 原片上的接缝与运动

- `junction.csv` 在既有连续相机对照下独立选择能拍到指定围挡站位的曝光。沿相同的展开坐标投影到压条、上白边、下白边和黄条附近。在原片亮度和 4:2:0 色差信号上分别定位蓝条台阶，至少 3 行同时出现变暗与向蓝色过渡，两种读数相差至多 3 px。白边和黄条各取三个不同高度，至少两处暗槽在 2 px 内形成共识。拒绝竞争峰、遮挡和越界，空值保留。上、下广告边的 `jump` 为台阶或暗缝两侧竖直残差的阶跃，已拟合并扣除局部共同斜率。
- `lower_cap_mm` 先按各自高度的水平导数将横向差值换算到围挡展开面，再用下白边减蓝条。正数表示从上到下向图像右侧移动。压条、白边和黄条的实体表面可能具有不同深度。只有上、下位置都通过检测的同一曝光才出现在 `matched.csv`。将两点连线外推到广告全高，扣除已登记的印刷竖边倾斜，得到 `equivalent_mm`。这是供检验的假设。没有用这条连线填补上白边的缺测，也没有把它加入几何求解。
- `sensitivity.csv` 在二维码左右竖边各取 17 处，重新解码原片，核对上一阶段同一位置的 Y 和掩码。独立读取 U−V 的蓝色至中性过渡，至少 8 个共同有效位置、跨度至少 36 px 才比较两种读数。另在投影横移小于 5 px/曝光的原生 Y 剖面上做 9、17、25 px 对称水平积分实验。后者是模拟，不能从核宽直接推算快门时间。
- `width.csv` 在同一镜头内取两侧剖面全部可用、横向运动最小且低于 5 px/曝光的一帧作相对参照。两侧水平投影尺度比分别须在 [0.8, 1.2] 内。左右边各自拟合 1 至 33 px 的奇数水平积分宽度，在 ±15 px 内独立搜索上下两组剖面的位移，组内取相关系数中位数，要求两组均至少 0.92 且峰值在搜索区间内部。没有共用左右位移或强制框宽。这个比较使用节目工作相机定位剖面。
- `gradient` 为原有梯度峰位置与按尺度换算后的参照位置之差，取右减左。`profile` 为整条剖面匹配的相对位移，取右侧上下两组的均值减左侧均值。单位均为目标曝光像素。`injected_change` 在目标剖面上再向左、右各移 3 px 后重估框宽变化量，期望为 +6 px，用来发现高相关性下的定位失效。只做诊断。保留 `paired`、`profile_only`、`scale` 或 `ambiguous`，统计交集时保留其中反向检查失败的值。

### 连续相机与共同参数

- 复用全片控制方程，重放有目标观测、候选剖面或旧版绑定的镜头。恢复原有材料身份处置和新增冰线、靶圈行，要求原始行数、增量行数、PTS 一致，恢复的控制点和既有连续相机对照的逐项差值不超过 1e−9。其他镜头的该广告导数为零，直接保留对应连续解。保留档案各自的路径、权重和采样位置。对原始点只追加共同场地导数及交叉项，原有 PTZ 信赖项保持原值。
- 每曝光、每条合格竖边只新增一个斜率乘实际跨度的差分约束。组内系数之和为零，共同平移无法制造倾斜。用稀疏消元去掉各镜头的样条增量，合并小型共同法方程后回代。各模型在相同对照上作一轮局部线性化，再按原生时刻和滚动快门精确复投。检验使用原来通过的全部剖面，斜率用远间距点对中位数。保留原始路径的曲面细分误差，模型的零增量严格对应原始点。
- `working` 为现有工作相机，`control` 为上游的连续相机对照，`ptz` 只增加差分观测并允许相机调整。`linear` 的切向剪切随版面横坐标线性变化。`split` 在接缝两侧使用不同切向剪切，在指定半宽内连续过渡。`graded` 在此基础上叠加随横坐标增长的一项。`depth` 改沿围挡法向。`mixed` 同时允许切向和法向变化。`installed` 在分区切向剪切外再调整左右横移、整体高度位置与高度尺度。参数单位为 mm，剪切量是顶到底的位移差。过渡带宽度是试算条件。条件数按未加入先验的约化矩阵计算。
- `metrics.csv` 按节目、机位、镜头与材料报告绝对误差中位数和 P95。`source` 与 `archive` 各用本版原始点，按二维码四边的路径段分别验收。`ice`、`rail`、`other_print` 复投受影响镜头中的其余当前原始点。`drift.csv` 保存每曝光带符号的上下错位。`extra.csv` 复用全场回放额外窗口的独立相机与原生剖面，只改几何，不回代这些窗口的相机。`clock.csv` 在每次曝光与镜头内中点检查场地探针和画内广告探针，位移相对 `control` 计算。中点没有新增图像观测。


## 运动模糊下的广告竖边与材料复核 · house-panel-motion

沿用 `house-panel-joint` 的 `--spec`、`--house-fit` 和 `--out`，在 `ptz-experiment` 指定 `--stage house-panel-motion --resume`。赛事配置放在 `ptz_panel_motion.json`。结果在数据盘 `opening_joint/separation/panel_motion/`。已有结果按上游回执、代码、配置、登记复核档案与产物散列复查。全片原始行、档案及已有增量均保留，统一使用原片整数 PTS。

### 从图像位移到相对约束

- 原片取 17 行，每行 65 个亮度样本。按相同位置的水平投影尺度把同镜慢速剖面换算到目标曝光。对目标中央 43 个样本，在 ±12 px 范围内枚举位移，对参照剖面用 1 至 33 px 的奇数水平积分宽度模拟模糊。亮度只允许带正则的加性变化，每条剖面扣除均值差平方项的 70%。在宽而平缓的边缘上，自由增益和偏置会让不同位置得到近似的相关系数。
- 每侧上下各 7 行分开估位移，每组去掉误差最大的 2 行。两组共用这一侧的模糊宽度分布，按最小损失附近的指数权重汇合，再对位移峰作亚像素插值。左右边各自求解。模糊宽度只用于比较成像剖面。
- 要求峰在内部、每组目标信号标准差中位数超过 1.8、相对均方根误差不超过 0.6。原剖面及分别平移 ±3 px 后都应可解，每端回收误差不超过 1 px。另测 +1.5 和 −4.25 px 的非整数位移，独立报告。相对框宽定义沿用上一阶段，`qr.csv` 保留相同曝光、相同参照的上一轮 +6 px 试验。另测 −6 px、共同平移 +3 px、非整数扩宽 +5.75 px。位移试验衡量定位响应，绝对位置另查原画。
- `sides.csv` 汇总已登记成对竖边。要求高度至少 70 px、方向与画面边界合格，逐曝光排除遮挡和转播图层。参照帧须在同镜、同侧、运动小于 5 px/曝光、尺度比在 [0.8, 1.2] 内，有有效梯度且不能使用本帧。仅对没有整边参照的指定广告重取两段印刷高度，`segments` 为从上到下的比例。同帧同路径只记一次。原整边结果保留在 `sides/`，补读在 `segments/`。
- 对有稳定亮暗平台、无明显反向笔画且只有一次半高穿越的目标剖面，用原画半高位置单独核对梯度峰和参照传播位置。以同一批同时有三种读数的曝光比较，`all_pairs` 含位移试验失败者，`paired` 要求整数检查通过，`verified` 再要求非整数检查通过。没有半高位置时留空。按横移绝对值以 5、15 px/曝光分组。`attention.csv` 记录尝试过但未解出、位移检查不稳定或非整数检查可疑的记录。

### 白框、广告外沿与历史搜索范围

- `positions.csv` 对两版的每条白框竖边读点保留原行号、像素、版次、保护状态与原工作相机投影。`working` 为法向残差，`direct` 为读点横坐标减同一高度的原画亮度边，`transfer` 来自慢速参照和相对位移。只在有支撑的高度内比较。
- 左白框可能被广告外沿替代时，在原读点附近核对先变暗、蓝色增强、再变亮的顺序。须靠近外沿投影 3 px 内、白框预期在右侧 7 至 24 px、同版同曝光至少两处相距 6 px 以上，且通过遮挡检查。`identity.csv` 比较原工作相机下同一像素对两条边的横向距离，提名时已使用外沿距离门限。原始身份和权重保持原值。
- `cross.csv` 单独在 U−V 剖面检测白框边。亮度和色差各需至少 8 行、跨度至少 36 px、直线拟合内点距不超过 1.5 px。两者在读点高度相差至多 1.5 px 记为 `agree`。均距原读点超过 5 px 记为 `displaced`。档案行的 `current` 使用同曝光同侧相邻当前原始点插值，要求夹住目标高度且跨度不超过 32 px。
- 可选的 `archive_profiles` 指定档案包所属运行目录下的原始搜索记录、摘要、相机摘要、材料和当时的接收半径。核实视频、时基、场地和旧版原始坐标，按整数 PTS、原始路径和精确 UV 回查。用已保存的搜索中心、法向、偏移重建并核对原 UV。`seed_direct` 和 `seed_chroma` 是搜索中心到两条原画拟合直线的带符号垂距。两种观测一致、同侧，且各自垂距绝对值都超过当时半径，才判 `unreachable`。这给出了原搜索无法覆盖该边的证据。没有任一项证据时相应字段留空。

### 连续 PTZ 试算

仅把指定实例的合格相对位移纳入联合试算。目标曝光投影增量减去按尺度比缩放的参照曝光增量，保留两次滚动快门投影对共同参数和样条的导数。对同侧同端重复使用同一参照的约束，按单位方差假设取协方差 I + rrᵀ 的逆平方根，r 为尺度比向量。同侧同曝光的原斜率差和上下两端位移平分一份新增权重。原始行全部保留。沿用上游各模型与整片复投检查。`relative.csv` 逐条记录相对测量，`metrics.csv` 中 `inferred_*` 为用慢速边传递的两端错位，`drift_*` 为原画直接读出的上下错位，两者高度跨度可能不同。另一个同版广告和其余广告的推广检查均不补入这里的共同参数方程。


## 旧搜索范围、印刷改绑与同源复读 · house-panel-recovery

沿用 `house-panel-motion` 的输入参数和输出根，指定 `ptz-experiment --stage house-panel-recovery --resume`。向数据盘 `opening_joint/separation/panel_recovery/` 写入试算结果。赛事的旧相机、相邻印刷路径与重合半径在 `ptz_panel_recovery.json`，搜索记录沿用 `ptz_panel_motion.json`。公共入口负责重放、原画复读、分步求解和数据核验。实际场地与相机登记保持不变。

### 搜索范围和改绑

1. 逐条按原片 PTS、路径和原始 UV 回查旧印刷记录。校验相机、场地、时基、节目镜头 PTS 数组，使用当时的曲面和初始站位复投，要求与存档搜索中心逐项一致至 1e−6 px。核查实际位移在当时接收半径内。`search.csv` 单独记录同站位换相机、再换同名白框模板的差值。换模板时要求对应的路径段一致。
2. 仅提名能精确追溯的自动取点，包括旧版指定材料与上一步提名的自动白框外沿。保留原始索引、站位、搜索中心和权重。固定点、交叉点、人工保护与无法追溯的读点不可改绑。有限的站位搜索半径记录在 `bounded`，自动生成的有限搜索与显式保护分开处理。跨版本共享权重时只允许已核实的机器读点参与。
3. 在原始 UV 处取 81 个水平原片样本及上下相邻行的中位数，逐位置排除人像、图层与边界。对原读点附近的变暗边检查亮度下降、蓝色增加。用工作相机和上游连续对照分别求同一图像高度与候选有限路径的交点。闭合屏幕只取登记分支。两个投影都须在 3.5 px 内，原路径至少多偏 3 px，同一曝光至少有另一处高度相差 6 px、相邻曝光至少有一处证据，横向偏差须在 2 px 内一致。左白框还须有原外沿复核或同曝光分开的白框读数。登记版本、真实像素、原始行号和整数 PTS 保持原值，试算只调整关联的材料和曲线上对应站位。

### 白框复读与重复读点

- `recovery.csv` 中 `x/y` 是原始点，`dark_x` 是原位置的明暗过渡，`luma_x` 是新测白框亮度边的横坐标。首先在原点左右 28 px 搜索蓝色至中性或反向过渡，拒绝竞争峰，再检查方向相反的亮度峰。两峰相差至多 2 px。与上游同曝光、相同高度的亮度及色差拟合线分别核对。
- 白边窄、五像素亮度窗口进入二维码内部时，另走 `short_flank`。须先有两种原画拟合线且差值不超过 1.5 px。在亮度线附近重新检测亮度峰，位置差不超过 1.5 px，梯度至少 3，内外 2 px 的亮度差至少 20，内外 5 px 的色差变化至少 5。两类通过者记为 `confirmed`。只有在外沿已改绑的情况下，额外接受有双通道实测、上下至少 18 px 跨度及紧邻曝光一致支持的左框位置。没有用拟合线或邻帧推算值补成观测。
- `reread` 表示复读通过，`add` 表示加入方程。先检查该曝光两版原始点和此前通过的新增点，2.35 px 以内不重复添加。一次原始读点带来外沿和白框两个实测位置时，平分原平方权重。二维码内部没有对应图形路径的冲突点，按重复测量差与 1.5 px 尺度计算柯西权重，原点保留正权重，若新增点可用则分得余量。每个改绑点和同一曝光同路径邻域的平方权重之和不超过原邻域中最大的单点平方权重。重合邻域取各自上限中的最小值，不把首尾分离的点串成一个组。见 `weights.csv`。

### 分步试算与复投

- 同一批原始行和同一组连续样条基上，先重现上轮共同参数，要求每项相差小于 1e−7 mm。`previous` 为复现，`material` 只改材料，`pixel` 再加入去过重的白框像素并分配源精度，`balanced` 再限制旧点与现有点重合时的总权重，`current` 最后仅把新增的白框读数按实测纵坐标绑定到现用模板。每次先扣回受影响的原贡献，再重建原始梯度和双倍相机信赖项，保留其他材料和样条先验。重算相机对照与场地交叉项，回代时计入相对原连续对照的控制点变化。
- `checks.csv` 用相同的读点比较原绑定、改绑及两版白框位置。`colour` 对应旧版，`colour_current` 对应工作版。色差用于身份复核，新增像素的横坐标取自亮度峰。两者来自同一原片。每一步同时报告只调相机和分区剪切联解。`metrics.csv` 等全片表使用最后一组方程，保持上轮全部原始标签与样本数量，方便识别整体退化。`clock.csv` 检查各镜头每次曝光及帧间中点。额外回放窗口沿用各自相机。


## 横摇拖影与副机读出时间 · house-panel-blur

用 `ptz-experiment --stage house-panel-blur --resume`，保留上节的 `--spec`、`--house-fit` 和 `--out`。入口复验上轮摘要和文件指纹，向数据盘的 `opening_joint/separation/panel_blur/` 写入新结果。节目绑定、场地与相机登记不变。求解和复投使用原片整数 PTS，时间单位取自相机原生时基。

### 三种画面证据

1. 在已有可测左框或右框倾斜的曝光中，按工作投影相邻曝光横向位移绝对值至少 9 px、外接范围至少 48 × 100 px 提名。解码框外左右约 22 px、上下约 10 px 的亮度，排除人像、图层和裁切。遮挡未通过时保留失败状态。色差复用上游同一 PTS 的原片 U、V 读数。
2. 同镜头内选择位移模长不超过 5 px、左右框都能直接量斜率的最慢清晰曝光。按四个工作投影角点把参考图变换到目标画幅，在水平和竖直两个方向以相邻曝光位移的 0.50、0.65、0.80、0.95、1.10 倍做居中积分。仅由内部图案决定有效拖影长度。该值还会受参考帧清晰度、缩放和编码影响。
3. 分别用内部纹理、左右边缘区域拟合二维仿射变化，允许亮度偏置和增益随高度变化。拟合内部时按横移排除边框附近区域。边缘区域也可能包含内部图案，两者共享同一次曝光。分别在目标帧施加全高 ±3 px 倾斜，检查是否恢复增量。再换相距至少两个曝光的另一张清晰帧，检查用其自身实测倾斜回推的结果。
4. 用 U−V 剖面独立对齐上下两组横截面，核对整像素和非整像素平移。白框色差与蓝底外沿色差分别存入 `colour_px` 与 `outer_blue_px`。内外侧材料分开，蓝底外沿仅作旁证。缺测保留空值。
5. 所有相对位移换算到该侧原始亮度线的实测高度范围。正值表示下部向右。用未加倾斜的清晰参照及模拟拖影重跑原梯度峰，在相同高度范围要求至少 8 个内点、跨度至少 36 px 且覆盖原跨度至少 65%。`sim_*_hits` 为筛选前检出数，`sim_bias` 只记录两次均通过时的差值。模拟没有通过时不能将个别偏峰当作拟合结果。
6. `pixels.csv` 的 `raw` 是原梯度对工作投影的上下差，`*_texture` 和 `*_margin` 是纹理或边缘区域相对参考曝光的运动残差。后缀 `_inferred_texture` 和 `_inferred_margin` 另加参考曝光的实测倾斜零点，属于推断。换参考帧所得的最大差值记为 `repeat_error`。同一曝光的两侧会共用一次内部测量，统计时区分曝光数与边数。

### 权重、读出时间与验收

- `previous_split` 重建上轮分区剪切，先要求所有共同参数复现到 1e−7 mm，固定样本的各组 P95 复现到 1e−6 px。`blur_split` 只调附加倾斜的精度。`timing_split` 只对被测机位试用共同读出时间。`combined_split` 同时做两项。各项回代连续 PTZ，`*_ptz` 单独给出固定安装参数的相机试算。各试算都保留工作投影、连续对照和固定的原始横截面。
- 纹理与同侧边缘相关系数均须至少 0.90，增益 0.65 至 1.40，正负探针最大误差 0.80 px。第二参考复测、内部与同侧、色差与同侧的允许差值取上游 `contrast_sigma_px`。色差缺测时要求另一侧边缘通过相关性、探针和差值检查。证据冲突时保留原精度。通过时比较原梯度倾斜与清晰参照实测倾斜加两种相对测量均值，差值记为 d。只将该条附加倾斜精度乘以 1/(1+(d/σ)²)，原始点与原有相对约束保持原权重。
- 用其他广告的原片竖边扫描 0 至 19 ms，步长 1 ms。按同镜头、同侧、同参考 PTS 分组，要求至少 4 对。每组先除去缩放、扣除中位数、再恢复各自尺度，消除共用参考的未知倾斜。取横移至少 9 px 的样本，以每镜绝对中位误差按读数加权平均选择候选。扫描和复投均用同一批原片。见 `timing.csv` 与 `outside.csv`。
- 改读出时间时重新计算每个原锚点的有限投影变化，在原控制点基和原锚点权重上求一次连续 PTZ 响应。保留上游重绑、零精度记录、补点、轮廓约束和信赖项。再消去各镜头的样条增量，求共同参数并回代。这个试算沿用原线性化和正则项，验收用实际改变行时刻后的完整投影。包含 `metrics.csv`、`drift.csv`、`clock.csv` 和固定相机额外回放的 `extra.csv`。比较其他材料时，覆盖范围扩展到该机位所有镜头，跨方案须在本轮表内比较。时钟表记录对连续对照的探针位移，不能当作图像误差。


## 广告外沿、不同景深与行读出时间联合试算

在已封存的 `house-panel-blur` 后运行 `--stage house-panel-depth --resume`。赛事配置见 `ptz_panel_depth.json`，输出位置为数据盘同轮 `opening_joint/separation/panel_depth`。只写试算结果和观测证据。场地、广告、安装登记及工作相机保持原值。

### 原片读数

- 按原片整数 PTS 解码 YUV。先检查整个搜索带的图层和遮挡，再以 7 行中位数沿广告向白墙寻找明暗跃迁。外侧需保有 27 px 稳定白墙，蓝底另查色差。排除多个强边缘。若 12 px 内覆盖至少 85% 的亮度变化且白侧已平稳，使用近端半高。宽拖影向内寻找连续稳定的暗端，以完整亮度范围取半高，检查 15%、50%、85% 三个交点及近似对称性。保留短窗读数和过渡宽度。缺少一侧或有强反向纹理时记为失败。
- 同曝光至少两个高度相差 5 px 以上且与相邻原生曝光相符。不填补缺失曝光。只允许配置列出的自动梯度材料重读，锁定点、固定点和遮挡门控不得改动。原视频、旧观测文件和材料站位不写回。对同侧同曝光，仅补齐原有点尚未提供的精度，最高一票 σ=0.5 px。验收按实际传感器高度重新求投影交点。
- 冰带复用原片双侧暗带检测，至少 4 列、总宽至少 96 px，记录失败截面。新读数排除同材料 8 px 内的重复观测，每个曝光每条色带附加精度最多相当于 4 个标准点。保护点附近若另有实测色带，单记冲突，保留绑定和精度。
- `measurements.csv` 保存各高度成功与失败。用 `corrections.csv` 核对原 UV 横坐标、原高度、来源行、自动标签、复读坐标和处理结果。`conflicts.csv` 给出冰线竞争证据。色带 NPZ 的 `scans` 沿用 `ptz_material_audit.broad` 列序，`valid` 定位成组截面，`errors` 只含这些截面，`columns` 给出相机顺序。

### 联解与回放

- 逐轮按当前物理相机重新投影所有有效原始材料及补充点，沿冻结的原画法向求残差。继承上游材料裁决、零精度、轮廓对 PTZ 的法方程和时间先验。每镜独立消元连续 pan、tilt、log-f 增量，保留原三次样条节点、原生时基和镜头边界。行时刻反馈进入机位、入瞳、像素纵横比和 Brown 畸变导数。用实际相机微扰复查导数，全焦段检查光线覆盖余量。
- 同曝光内按主方向比较冰面和远处围挡、印刷。法向分量绝对值至少 0.94，冰面比远层中位深度近至少 5 m，两组各至少 4 点。求解时用各组接近中位数的点构造一条相对约束。验收统计两组全部合格点各自有符号中位数之差。附加约束共用原读数，不计入新采样数。其他广告竖边按同物料、同参考曝光去除共享偏移，目标广告沿用原片上下差和跨曝光相对读数。
- `isolated.csv` 先比较单镜只动 PTZ、加镜头畸变、放开全部物理参数。正式表中 `working` 为原工作相机，`control` 为上游连续对照，`previous` 为上轮固定广告安装的 PTZ 解。`shared` 在各镜原有标定上加同一组物理增量。`pooled` 再允许同一节目各镜共享有先验的增量，读出时间仍全体唯一。`fixed` 用上一轮独立扫描的读出时间固定重解。`guarded` 对加重旧偏差的部分附加单侧代价。各项物理增量按配置的三倍标准差限幅，读出时间按配置区间求解。各组到界时同时重解其余自由变量。
- `solution/<模式>/fit.json` 保存变量顺序、物理单位、每轮结果、节目顺序和哈希。首参数为绝对毫秒数，机位和入瞳用 cm，镜头增量乘 `units` 得实际系数。每镜小型 NPZ 含 PTS、时基、连续相机和父输入摘要。`rig.csv` 的 step 和 bend 分别为同一世界点的投影修正量在相邻曝光的差、在中点相对两端平均的差。它们衡量时间变化，不能代替原画残差。
- 全镜头同源零留出。未调整机位重复上轮固定安装解。`metrics.csv` 按固定原始包给出 `source`、`ice`、`rail`、`other_print` 与 `raw_*`，另列材料裁决后的 `fit_*`、独立复读的 `outside_*` 和 `stripe_*`、同曝光景深差 `depth_x/y`。横截面、相对运动及推断沿用上轮前缀。P95 在绝对值上计算。时钟、原始行数、补充量、旧曲线及旧评分必须复现。验收结果保存在 `summary.json`，再次运行检查上游与全部封存文件摘要。


## 复核保护标签和跨焦段共用试验

沿用 `house-panel-depth` 的输出目录和输入，统一入口为 `ptz-experiment --stage house-focal-transfer --resume`。同赛事 `ptz_focal_transfer.json` 选择复核镜头、自动处理标签、材料和焦段边界。上游联合解 `pooled` 的共同读出时间需与配置吻合。数据盘产物在 `opening_joint/separation/focal_transfer`，候选相机写到 `solution/<模式>`。运行前核对已封存的父输入，重复运行校验本次摘要。原始材料、工作相机和场地登记保持原值。

### 原画和材料身份

1. 以原始行、整数 PTS、原始 UV、路径及站位定位记录。按配置枚举旧的受保护冰面记录，并加入相同镜头的中线作为对照。仅配置白名单里的自动复核标签可改变试算绑定，锁定的固定点、门控点、有限搜索半径点和对照保持原状。保留上轮其它材料的零精度裁决。
2. 为每个点在原曝光、前后各一个原生曝光和沿材料两侧 16、40 px 取横截面，同一站位沿原投影跟踪。每个位置再用三条相邻剖面核查双侧色带。竞争材料在有限路径内求最近点，在工作版和上轮联解两套投影下交叉检查。原路径法向差和上轮原路径距离均至少 8 px 才触发重判。
3. 转绑要求新带距离分别不超过 6 和 7 px，本曝光、至少一个相邻曝光、至少两个侧向位置有双侧带心证据。另需同曝光成组横截面，或唯一性、距离及远侧截面同时通过。同曝光同目标 4 px 内已有读点的重复项停权，密集采样按近邻和每条带的数量限权。两套投影的围挡覆盖和实测踢脚板下沿可否决冰面解释。仅在同曝光同组跨越 60 px 以上且至少 12 点中的 95% 有围挡证据时允许整组否决球门区读数。交叉不清、遮挡、缺证等逐项留痕。
4. `identities.csv` 和 `source.npz` 保存逐点判定与原始证据。`identification.csv` 按最初来源分组，能在同一台相机、同一组坐标上比较改绑前后。`metrics.csv` 中的 `fit_*` 按当前有效材料归组，`ice` 和 `raw_*` 始终回放原始包，包含零精度点。所有 P95 为绝对像素误差的第 95 百分位。
5. 外圈以投影圆心决定亮度梯度极性。远侧蓝压条上沿和黄踢脚板下沿读取原生色度 U 的上升沿，近侧顶板单列并与来源标签核对，用无歧义的亮度边缘复核。保留未通过的遮挡、弱梯度和边界读数的原权重。通过的按各材料初始误差分布连续提高尾部精度，同一读点仅计一次。`focus.csv` 分别给出整组、复核子集和重新测得的亚像素梯度峰。外圈按法向水平分量绝对值 0.13 划分斜弧与平弧，分区只用来验收。已发现错边的广告侧，仅在本曝光多个高度和相邻曝光均通过时提高该侧权重。

### 跨焦段和连续相机

- 固定原工作相机的逐曝光 fx 分箱，拟合时不切换焦段参数。每镜按自身实际变焦范围的 41 个分位采样，利用 5×5 画幅网格的投影位移估计共同 Brown 初值。共享十项系数，包括 k1、k2 及其随对数焦距的斜率、两项切向和四项广角修正。k2 及其斜率沿用共同初值，其余八项进入更新。广角全画幅覆盖不足时只调广角 k2 初值。若某一步逼近覆盖界限，缩短共同畸变步，并重新消元求其余自由变量。记录 `history.csv` 的 optical 比例与 `rig.csv` 的全焦程余量。
- 相同读出时间下，`untied` 继承各镜原标定并拟合全体及分节目增量。`lens` 约束绝对 Brown 系数相同。`pivot` 约束按米换算的三维旋转支点相同。`both` 同时约束两者。主点、安装轴、其它杆臂和入瞳仍保有各镜原标定基础，不能把支点试验解释成整台相机外参完全相同。四种条件均用同一批材料、轮廓、时序约束和连续 PTZ 节点。
- `balanced` 采用原标定基础及全体和分节目增量，联解共同读出时间和逐镜连续 PTZ，加入上述原画复核权重。`prior` 对应上轮 `pooled`，`working` 对应工作版。`focal.csv` 按焦段、节目和镜头统计相同有效当前读点，`secondary.csv` 只统计目标机位。`metrics.csv`、`clock.csv` 和 `outside.csv` 包含全片原始行和时钟回放的四组对照及上游基线，未调整机位复用上游解。帧间中点是连续模型检查。


### 同曝光冰面复核与逐镜增量

`matched` 与 `adaptive` 使用相同的 `companion` 材料。第一条为圆的外沿，第二条为直线色带，均在围挡复核镜头内读取。原画上通过有向外沿或双侧色带检查的位置按既有材料分组调整权重，保留其余读数。两组都沿用 `balanced` 的外圈、围挡、广告保护及所有连续 PTZ 约束。相同读数只应用一次修正。程序会核对曝光、原始 UV 和重复使用。

- `matched` 使用分节目增量，`adaptive` 把同一先验用于逐镜增量。两组均求解全体副机共用的物理增量和单一读出时间。每镜的增量在整段连续轨迹中固定，受各自先验的三倍标准差限幅，变焦时仍使用连续的 Brown 函数。每组读出时间自由求解，所以两组之间的差异也包括读出时间响应。
- `metrics.csv` 的四组相机为 `prior`、`adaptive`、`balanced`、`matched`。主机和端部机位沿用上游解。时钟表的 `trial_ms` 对应 `adaptive`。`focus.csv` 和 `focal.csv` 另含固定读出时间下的四组共用参数检验。`focus.csv` 中 `outside` 是原画多高度外沿、`verified` 为通过剖面的原记录、`gradient_peak` 加上新读出的法向亚像素偏移。
- `rig.csv` 是每镜相对工作标定的总增量。与 `history.csv` 该模式最后一轮全体增量作差，可核查局部增量是否到达先验界限。仅限基于各镜初值加增量的组别适用。读出时间单位为毫秒，支点和入瞳为厘米，畸变项按 `ptz_panel_depth.UNITS` 缩放。


## 物理参数到界与原画同列复核

在上一节的命令中改用 `--stage house-rig-balance`。该入口先校验 `house-focal-transfer` 的结果，再复建上轮观测、权重、整数 PTS 和连续控制量。赛事文件 `ptz_rig_balance.json` 只选择广告上沿的取样位置，实际版面和机位沿用 `ptz_panel_shape.json` 与 `ptz_panel_depth.json`。输出在同级 `rig_balance`，`summary.json` 校验求解及回放，`gap.json` 校验原画间距。两者均不登记参数。

### 物理响应和对照

- `profiles.npz` 保存消去连续 PTZ 控制量后的法方程和材料分量。`pressure.csv` 的 `hit` 始终取自起始解。`outward` 是计入局部先验后朝现有边界外的分数。`conditional` 按先验尺度归一化，取正则化法方程逆矩阵对角元的倒数减一。小于 1 表示在允许其余分量响应时，该方向约束弱于一个单位先验。这里的列相关描述局部线性响应，无法单独确定实物参数。
- `legacy` 从原解继续迭代，检查收敛和消元符号。`contour` 保持原来的 PTZ 正则项，通过每圈 64 个投影站点，把固定的圆锥中心与配对端点测量对物理参数的响应纳入每轮重算。`spatial` 进一步在两个景深、五个画面位置、原曝光和相邻中点上约束整体投影的改变量和相邻差分。辅助点使用零读出时间，真实材料仍使用逐行投影。辅助点仍可通过 PTZ 间接影响读出时间。`rays` 让辅助点也带逐行读出，仅用于诊断偏置。
- `precision.csv` 在同一材料和一个控制时间间隔内先合并带符号的分数，再求平方和，与各行独立平方和比较。取有效物理方向的中位比值，最小为 1。`scaled` 与 `cluster` 分别在 `contour` 与 `spatial` 基础上把每镜的整个局部目标除以此值，共同参数和逐镜物理先验不变。它检验重复采样的影响，未删去任何观测。
- `direct.csv` 和 `focus.csv` 比较所有试算。`metrics.csv`、`secondary.csv`、`clock.csv` 用相同原始包回放 `adaptive`、`cluster`、`spatial` 和 `scaled`，其中 `trial_ms` 对应 `cluster`。`displacement.csv` 沿工作解至各候选的直线路径积分逐行投影导数。各分量的有符号位移相加还原净变化，分量 RMS 不能直接相加。相机参数单位同上一节。

### 蓝条与广告顶边

在原始色度平面上对同一列及左右各 4 px 的平行列，依次检查蓝条上沿、下沿、广告顶边的正负正梯度。查询中心固定在工作投影，切换候选时沿两条空间曲线各自重新求同一列对应的站位。`sections.npz` 保存有效读数和拒收原因。`paired.csv` 只配对同镜同一 PTS 且首末两段各有至少两列有效的曝光。相对误差为原画间距减投影间距，配对差为首段减末段。只有目标机位切换候选，其余机位的同列复核固定工作相机。

`sections_summary.csv` 的 `side=-1` 汇总全部位置。对有效列按镜头等总权重拟合一次函数，损失使用 4 mm 尺度的伪 Huber 函数。高度等效值通过同列导数换算。用完整逐行投影分别试算只提高压条曲线和只降低广告上沿曲线，结果为 `rail_trial` 与 `panel_trial`，对应间距误差为 `rail_gap` 与 `panel_gap`。两次试算都固定相机，仅用于查明偏差来源。


## 同列六边、围挡安装与连续 PTZ 联合试算

沿用上节参数，将阶段改成 `--stage house-panel-height`。先校验 `house-rig-balance` 的相机、压条及原画取样记录，用赛事目录的 `ptz_panel_height.json` 选择接缝、误差尺度和专项冰线复测对象。结果在 `opening_joint/separation/panel_height`，分开存储连续相机、几何增量、原画读数、拒收原因和回放统计。旧工作参数保持原样。

### 同源观测和有限支撑

- 复用 `rig_balance/sections.npz` 的原片整数 PTS、取样列以及蓝条上下沿和广告上沿。从原片另测广告下沿、黄色踢脚板上沿和下沿。广告下沿要求亮度由暗转亮、蓝色度减弱、中心与至少一条平行列一致。踢脚板两侧采用原有双边检查。遮挡、裁切、竞争峰、次序异常和弱响应按 `bottom.json` 的编码保留在 `bottom.npz`。
- 对每条空间边分别按观测列反求曲面位置，重算滚动快门行时刻。有效集合在候选之间固定。六边完整的列用于分区统计，部分可用列的可靠边仍进入拟合。相邻边差只能在同列内建立。按曝光、横向分区和边类型分摊精度，绝对位置与相邻间距各占一半。横向首段和末段分别至少有两列上部有效观测时，才记录该 PTS 的左右差。
- 压条高差以广告展开横坐标的线性基表示。从配置的接缝附近平滑引入，右端在有限距离内回到登记位置。`cap_left`、`cap_right` 是直线外推端值。平面上的 `lift` 为广告中心抬升量，`rise` 通过真实旋转改变左右相对高度，`height` 沿短边缩放。宽度不变。蓝条宽和黄色上沿高度在全部试算中作为辅助参数，不能单靠这几个数确定实物尺寸。几何列单位为毫米，横滚为毫弧度。
- `seams.csv` 在各自高度沿围挡方向反求蓝色转折、下部白板缝和黄条缝的相对偏移。三者用独立原画测量。黄色下沿受反光、冰层和可见性影响，保留独立指标。拼缝差用于查错，未强加零差。

### 对照与验收

`working` 是现用解，`adaptive` 继承上轮试验基准。每次只重算支持该版面的镜头，其他镜头沿用对应的父解。全部节目统一回放原始包，零留出。直接测量、旧档案、由读数计算的差值以及帧间投影分别列示。

| 列名 | 相机与场地的自由度 |
|---|---|
| `control` | 保持相机物理参数与原版面，重算连续 PTZ 及辅助量 |
| `pose` | 在 control 上加每镜常量横滚，保持光心不动 |
| `cap` | 在 control 上加局部蓝条高差 |
| `installed` | 在 cap 上加整块广告的升降、倾角和高度 |
| `joint` | 在 installed 上加每镜常量横滚 |
| `anchored` | 采用 adaptive 的物理相机和 cap 的自由度，补入原画带心 |
| `surveyed` | 采用 working 的物理相机、时序和 PTZ 初值，其余与 anchored 相同 |

专项冰线用原始工作投影找到有限线段，按 32 px 列距搜索双侧都有支持的暗带。每次至少四列，跨度至少 96 px，检查带心差的一致性。历史读点沿法向另行复核。新扫描与原有同曝光同材料读点相距不足配置的阈值时只参加统计。新增同帧读数的总精度先限制到最多四列，再对复核通过的旧点和新增点使用配置倍率。倍率乘残差，进入平方损失时相应平方。只有后两项试算使用这组附加证据。所有试算均在同一批原画剖面上复核。权重或父解不同的试算不能直接按目标函数总值排序。

`metrics.csv` 按全体、活动镜头、机位、节目及镜头给出绝对中位数和 P95，单位为源图像素。`native_` 表示相应边可测的全部列，`six_` 只用六边完整列。`sections.csv` 和 `stripe.csv` 保留原画减投影的有符号中位数，向下为正。`paired.csv` 为左段减右段。`clock.csv` 同时检查曝光和帧间中点，`rig.csv` 的步长与中点弯曲量是对工作版的变化。`jacobian.csv` 记录连续投影方向导数与差分的核对结果。`summary.json` 记录各输入、参数与表格的校验值。


## 冰线带心、围挡纹理与变焦横摇

沿用上一节的实验目录和 `--resume`，使用 `--stage house-panel-sweep`。赛事参数来自 `ptz_panel_sweep.json`，镜头窗按镜内从零开始的曝光序号指定，左闭右开。取图、配对、量测与回放均核对原片整数 PTS 和时基。结果在 `opening_joint/separation/panel_sweep`。该阶段以 `house-panel-height` 的 `surveyed` 几何和曲线为对照，冻结场地，保持父阶段的材料身份、原始点、增量行与权重规则。

- `scans/` 保留全部被探测的带心和成败标记。沿已知冰线的宽松可见窗复测双侧暗带。每次试算重新求同一画面列对应的曲线位置和行曝光时间。`grid` 是带心实测行减重投影行。焦点镜头沿用父阶段补充观测，其他镜头扩大复测只用于核查，防止重复计权。
- `fixed.csv` 使用焦点镜头三个时段均满足覆盖率要求的相同画面列，记录每帧左侧带心残差中位数减右侧中位数。`contrast.csv` 只计每帧至少六列且跨度达到 220 px 的断面。`relative` 扣除该曝光的常数偏移，`curve` 再扣除直线斜率。角度、焦距、画面行、横摇速度和镜头导数用同机位比较。冰线平面内偏移和有效深度用三次样条沿物理位置展开，按去除直线后的形状估计。`same`、`other`、`pooled` 分别描述本镜、其他节目、合并读数的一阶诊断。它们不改变正式相机求解的零留出输入。`predicted.csv` 用于核对固定列的变化。
- `texture/` 保存避开冰面、人体和图文遮挡的原片匹配。两种初值、反向追踪和原片光度同时检查。只在围挡上保留每对至少 12 点、跨度至少 450 px 的证据。每对消去平移与等比缩放，稳健估计光学响应。每对精度总量以 24 点为上限。变更镜头参数后，从第一帧实测像素重新求射线和第二帧行曝光投影。`motion.csv` 的 `raw` 为二维误差，`shape` 已消去该对平移和缩放，`slope` 为垂直误差对起始横坐标的稳健斜率，单位 px/千像素。`pairs.csv` 保留有符号斜率。`optics.csv` 中 `initial` 为初始 p1，其余镜头系数给出增量，读出时间增量以秒计。
- `texture` 固定各镜独立纹理估计的 p1，仅重算连续 PTZ。`material` 同时求 p1、p2、k1、k1 随变焦的变化、读出时间与 PTZ。`combined` 在此基础上加入纹理的局部二次约束，按配置的相对权重施加。两组联合解在读出时间触界后重新求其余自由度。纹理约束在父解处线性化，回放重新做完整投影。`motion.csv` 额外列出仅替换读出、径向或切向分量，清零 p1，迁移同一增量及远景深度的敏感性。
- `clock.csv` 与 `metrics.csv` 保留全体镜头、曝光和中点。非活动镜头复用同一相机与残差。父阶段可比组逐项核对样本量、中位数与 P95，活动组因镜头范围改变单列。`rig.csv` 的 `actual_p1`、`actual_p2` 是绝对值，`p1`、`p2` 是相对工作版的千分单位增量。步长和弯曲量衡量相对工作版的投影变化。

## 原片相邻位移与行读出时间

使用 `--stage house-motion-steps` 先核验上一阶段，再运行两项对照。`solution/absolute_p1` 固定焦点镜头纹理试算给出的 p1 绝对值，在同机位的活动镜头重新求 PTZ。`solution/fixed_readout` 在各镜工作版的读出时间固定时重做联合求解。两组各有独立的时钟表、材料统计、连续相机和校验清单。

`steps/` 扫描所有镜内间隔。源时钟步长按相邻整数 PTS 差除以源步长计算。局部相机时长和样条节点间隔分别记录。若已调整过局部时长，仍在原相机的时刻取姿态，并按原片间隔检查位移。原片时间、原有局部时间和控制点均不改写。

1. 由相机运动相对邻近九个间隔的异常、源时钟缺口或已有局部时间调整选择窗口，各向前后扩四个间隔，不跨切镜。独立于相机投影，用双向光流和部分仿射估计复查背景。保留原生端点、反向误差、失败标记和内点身份。
2. 复用 `ptz_line_native.step_support` 与 `ptz_curve_repair.cadence`。至少 20 点、3 个空间格和 3 个有效邻居。平移、缩放和转动须符合邻域方向、离散度与幅度条件。`supported` 表示画面支持同向突增。`unconfirmed`、`insufficient`、`masked`、`pts_gap` 和仅已有局部调整的情形分别记账。位移倍数不用于替换 PTS。
3. 仅给工作相机增加 1 ms 行读出时间，逐原片间隔跟踪同一场地点的起点、中点和终点。`sensitivity.csv` 给出步长变化及中点偏离弦线的变化。`adjacent` 是突增两侧仍属普通的间隔。`ordinary` 为其余未触发的间隔。`steps.csv` 中 `local_` 指该间隔和相邻两个间隔的最大响应。中点是连续投影检查时刻，原片只提供端点实测。


## 限定范围的连续 PTZ 修复

`--stage house-motion-repair` 先校验上面的位移记录。只在已具备完整重算条件的活动镜头中，查找原画未证实同向突增、离切镜足够远、同一批背景点在工作相机下的转移误差中位数大于 8 px 的区间。画面有证据支持的突增和证据不足的区间都不自动修平。这个触发值和以下权重是本轮试验设置。

从工作相机和工作几何重新出发。在跳点前后各扩 13 个曝光。只允许完整支撑落在区间内的三次样条控制点变化。固定机位、镜头、时钟和场地。保留整镜材料目标，在局部把冰面与围挡行的残差倍率设为 2.5。每次迭代从第一帧实测像素重新求射线，以估计深度建立相邻两帧的投影差约束，每个合格帧对每轴的总精度为 180。投影差消去共同位置，只约束相对运动。射线交点属于模型推断。

结果保存在 `panel_sweep/steps/repair/<镜头>_<PTS>/`。每个候选单独从工作版出发，不拼接多个窗口。原始匹配端点和失败状态在 `tracks.npz`，按 `frames` 顺序及 `counts` 分段。按高位到低位解包 `flags`，前四位依次为前向成功、反向成功、通过双向与遮挡检查、部分仿射内点。`pairs.csv` 同时记录相邻帧和跨越跳点的多帧原画检查。跨 2、3、4、5、6、8 帧的匹配重新从图像测量，仅用于核查。所有原始材料观测按原有身份和权重规则进入整镜目标。

`materials.csv` 按整镜、前后各扩 48 帧的窗口、前后各扩 6 帧的中心区分别汇总原始材料，验证允许范围以外的残差未变。`clock.csv` 校验原有时钟、可见性和帧间弯曲量。相机字段给出与原控制投影的距离，`sampled` 是窗口内 PTZ 在像素尺度上相对相邻曝光直线插值的最大采样偏差。`solution/repair` 是候选，`summary.json` 记录校验值，入口不写入节目登记相机。


## 原片位移与连续相机局部时间 — house-exposure-clock

在 `house-motion-repair` 后使用同一个 `ptz-experiment` 入口，指定 `--stage house-exposure-clock`。输入沿用 `--spec`、`--house-fit` 和 `--out`，镜头与本轮试验设置由赛事目录下的 `ptz_exposure_clock.json` 给出。产物位于 `opening_joint/separation/exposure_clock/`。

### 读图与时钟

1. `screen/` 逐镜保存每个相邻 PTS 的四分之一分辨率扫描。画面差保留运动员区域，特征跟踪排除选手和转播遮挡。无相机初值。合并旧时间诊断和新提名，在原分辨率核对前后向跟踪、空间覆盖、同向速度比和邻近四步的波动。复用 `panel_sweep/steps/` 的原始像素和失败标志，新增窗口写入 `extra/`。
2. `timing.csv` 逐项给出整数 PTS、原局部间隔、候选间隔及依据。已调整的间隔维持原值。新突增用原画前后步与邻域运动的比值推断两倍或三倍间隔。只有画面差接近消失、全分辨率背景几乎静止且下一步有突增时才试算共用姿态。曝光间隔属于推断，全部展示帧和原始观测保留。
3. `solution/local/` 里的 `pts`、`tb` 和 `source_time` 对应原生展示时钟，`prior_time` 和 `time` 分别给出旧、新相机局部时间。按原片帧索引求姿态。相邻时刻分数为 α 时，在两条局部时间之间按 α 插值，再由原生求投影器计算传感器行曝光时刻。重复展示的局部间隔可为零。跨镜头不插值。
4. `clock` 先带入上一阶段已识别的虚假跳点修复，再以每个曝光中心姿态为等式约束，最小化变动区域的样条二阶差分。共用时刻取两次原姿态的均值。`local` 进一步用背景位移和受影响的原场地观测联合调整局部控制点，覆盖三次样条支撑及极端传感器行。约束每个控制点的改变量和二阶差分，抑制细结点在曝光与中点之间的振荡。局部候选固定镜头和场地。
5. 已经加长过的间隔也重求内部曲线，时长保持不变。对每镜第一步和最后一步单独检查帧间偏离，补查超过 8 px 且尚未提名的窗口。若有至少 20 个匹配和 3 个图像分区支撑，另做 `cut` 试算。支撑不足时记为 `cut_weak`，保留原始检测和时长。若单侧窗口存在至少 20 条可约束横摇的印刷观测，按这些观测的传感器行中位数对齐局部姿态，并按背景覆盖分区数与 24 的比值缩放运动精度。全程不跨切镜取样。`interval_bounds.csv` 记录每镜工作版、局部候选与筛选版的最大偏离及反向运动上界。

### 联合对照与验收

四组联合试验均从局部候选开始，恢复各批材料原有的身份与权重裁决，加入原画横截面、广告轮廓、跨帧纹理及相邻步的位移。每轮分别消元连续 PTZ 后更新共同场地和镜头参数。其余镜头保持各自局部候选，仅在回放中应用同一组场地参数。

| 列 | 求解范围 |
|---|---|
| `joint` | 共同压条、广告安装、分镜畸变、同机位共用读出时间、连续 PTZ |
| `locked` | 锁定原读出时间的同一组求解 |
| `guarded` | 固定广告安装，增加按帧对归一的多帧原画位移约束 |
| `rigid` | 在上一组基础上固定畸变和读出时间，仅解共同压条及色带边界与连续 PTZ |

`motion.csv` 的 `match` 为该步固定原画内点的转移误差中位数。`nearby` 和 `tail` 为附近最多九步合并后的中位数和 P95。`sampled` 为该步及左右相邻一步的最大帧间偏离线性插值量，单位为 PTZ 像素等效值。`step_1ms`、`bend_1ms` 在同一场地点上单独增加 1 ms 读出时间，记录相邻步与中点弯曲的最大变化。`cross.csv` 单列跨越虚假跳点的多帧检查。`windows.csv` 按前后各扩六次曝光的窗口回放原始材料，保留横向和纵向误差符号。

`metrics.csv` 同时保留原绑定、按实测竖边与冰带重新定站的检查、求解时实际材料身份三种统计。`fit_current_*` 与 `fit_archive_*` 用进入目标的正权重站位重放，`fit_recovered_*` 等为额外复读。各列误差按像素统计，不再乘求解权重。`clock.csv` 回放每次曝光和中点，核对原帧数、行数、可见点和可见时刻。

`selection.csv` 只在整镜局部候选与工作版之间选择。试验容差见配置的 `limits`。逐事件检查原画位移及邻域误差、帧间弯曲和各批冰面、围挡、广告的局部 P95。任一窗口超限，整镜记作 `review`，在 `selected` 中使用工作版。程序可用 `rinkspace.session.ptz_exposure_clock.selected_camera(v, out)` 读取这组试算，`out` 指向上述阶段目录。读入时校验选择表与候选文件摘要。节目登记和共同场地不随试算变更。

## 镜头畸变、围挡与靶圈的相对投影、有限搜索窗 — house-lens-depth

沿用 `ptz-experiment` 的原片、几何、存储限制及恢复入口。上一阶段为 `house-exposure-clock`。赛事配置取自 `ptz_lens_depth.json`，输出为 `opening_joint/separation/lens_depth/`。整镜比较均使用同一组原始 PTS、原生时基与全部原有正权重观测，继承既有身份及零精度记录。时钟局部解只作为候选的初始轨迹。锁定场地、安装和读出时间。

| 统计列 | 含义 |
|---|---|
| `working`、`previous`、`local` | 工作版、上轮整镜筛选版、上轮局部轨迹候选 |
| `flex` | 两个重点镜头各自放开 p1、p2、k1 和 k1_zoom，联合连续 PTZ |
| `restricted` | 围挡试验镜头锁 p1，印刷试验镜头固定镜头参数 |
| `alternative` | 围挡试验再放开静态机位高度，印刷试验降低搜索范围不足的旧观测精度 |
| `proposal`、`selected` | 本次保守提案及通过整镜复核后的选择，其他镜头沿用 previous |

- `attribution.csv` 固定上一轮 guarded 的控制点，双向替换单一光学参数或读出时间。它与重新拟合的 `rig.csv` 分开。求解复用 PTZ 消元及原片六边交点，逐次在实际图像列重算交点，法线导数为 dy − slope × dx。`pulls.csv` 给出首步消元后的分材料右端项。各分量的单位沿用 `ptz_panel_depth.PARAMS`，不能直接跨参数比较大小。
- 围挡提案在局部时钟解上叠加三个平滑、有限支撑的控制基函数。原材料、对应运动、轮廓和截面仍在目标中，另对各类原始误差的平滑绝对 P95 增幅施加单边惩罚。其过渡宽度为 0.2 px。验收仍用未平滑的原始 P95 和原有 `limits`。局部窗口检查及跨步运动分别在 `windows.csv`、`motion.csv`、`cross.csv`，统计多步时剔除本身的相邻一步。
- `section.csv` 在指定窗口复读相同曝光、相同图像列的蓝压条、黄踢脚下沿与靶圈。黄条用色度半高，弧用三个平行剖面的有符号亮度梯度。误差为观测 y 减投影 y，向下为正。gap 为弧误差减下沿误差。梯度失败、遮挡、极端斜率、无有效交点分别保留原始地址或状态，缺测不填零。
- `coverage.csv` 列出每镜的原始可滑动弧样本、尝试与有效数。以同帧下沿读点作为可见墙面分支的种子，按配置限制横向距离，在弧读点的实际 x 处重新测量下沿。法线竖向分量绝对值须大于 0.94。原弧附近复读只检验有无相符的梯度，不能排除所有邻近图案。每镜的 `sections/*.npz` 保留原行地址、PTS、复读值及失败标志。仅 `valid` 为真的误差可用于比较。
- `depth.csv` 按镜头、圈层与近远弧分组。`arc_pairs.csv` 同一曝光同一圈层的两侧互为横向最近邻，分别统计横向差不超过 24 px 和 1 px 的结果。每个曝光先取中位数。mid 是两弧 gap 的均值，span 是近弧 gap 减远弧 gap。ice 和 toe 单列相应的冰面与下沿差值，检查方向是否由下沿引入。mid 是图像中两弧的中点误差，不能直接当成三维圆心的偏移。两档样本有重合。
- `ink.csv` 逐条重放历史自动读点的原搜索相机、方向、范围和原片坐标。用相同曝光中至少两处白框复读、两个既有相机解、历史版与当前版边界及宽搜索重复性判断搜索是否受限。仅对缺乏重复支持、超出原范围且偏水平方向的可疑自动读点引入额外不确定度。正权重保留，已重绑、已复读和受保护点不变。宽搜索峰值不自动改绑。模板间的比较仅用于能对应的白框边界。
- `print_steps.csv` 直接在同一组 PTZ 控制点和局部时间上回溯步长。检查原始、重绑、已复读和直接白框读数，要求当前与复读白框、上轮修订组均改善。再按上轮运动、曲率、材料容差和本轮分组审查决定是否整镜采用，失败则沿用 previous。
- `metrics.csv` 同列回放所有候选，含上一轮全部筛选版基线。`selection.csv` 给出本轮选择及整镜帧间上界。`rinkspace.session.ptz_lens_depth.selected_camera(v, out)` 可显式加载筛选版。调用方传本阶段目录，读取器校验上轮清单、选择表、相机文件与原片身份。场地及节目登记不随试算变更。

## 同列冰线、靶圈色带与共同半径试算 — house-ring-scale

统一入口 `ptz-experiment --stage house-ring-scale --resume` 先校验 `house-lens-depth` 的筛选结果，读取赛事目录的 `ptz_ring_scale.json`，输出在 `opening_joint/separation/ring_scale/`。相机固定为筛选版，各节目沿用各自的标线光学平面。原片使用整数 PTS 和原生时基，曝光及帧间中点的同场地点均重新投影。补测用于检验，重复读到的原片像素不增加求解票数。

### 同列复测

- `clock.csv` 对照每镜原始行、既有零精度、复读和增补，`coverage.csv` 对照取样、遮挡、边缘与控制线数量。原有重建零留出。全片先按外圈投影可见性分配列，在图像左右极值中点和半宽的正负 24%、43%、54% 处采样，无需已有靶圈或围挡读点。部分镜头只覆盖一侧。画面列固定，使用连续相机的逐行投影求交。
- `scans/*.npz` 保存每列的帧号、PTS、x、四条边的预测位置与曲线站位、相邻图案距离、两侧各三条原画亮度剖面、踢脚下沿和蓝漆弧检测状态、直线站位对应的列号与检验量。遮挡、边界缺失和弱信号保留状态。每条剖面沿局部斜率对齐五列，三个剖面中心相距 12 px。下沿沿用黄条色度半高定义。球门区只复读半椭圆外弧，要求亮度和蓝色度同时支持，和球门线分开统计。
- `lines.csv` 的 seed 为初始通过的暗带。直线必须有双侧半高、三处剖面一致且无强竞争峰，对比度至少 3.5 级、宽 2.5 至 21 px、偏移小于 12 px。controlled 要求投影到同列其它冰纹的局部垂距还大于实测偏移绝对值加半带宽和 6 px。这样能排除搜索位置原本清晰、取点后却靠近另一图案的情况。记录保留原标签。
- `bands.csv` 四个交点从上到下为远侧外界、远侧中界、近侧中界、近侧外界。亮度先找一降一升的有符号边缘，搜索窗每侧 15 px，不按残差大小择峰。以三条剖面的中位亮度拟合线性背景减去均匀色带与高斯核的卷积，两侧分别估计边界、对比度和等效模糊。要求带宽至少为模糊标准差的 2.6 倍、宽度标准误小于 1.9 px、近远两条带保持分离。narrow 和 wide 将模糊标准差固定在估计值的 75% 和 125% 再拟合。该敏感性检验只覆盖对称高斯成像假设。clear 限制四条边的投影到其它图案估计距离均大于 6 px，含相交风险的列另列为 ambiguous。
- 四个 y 误差均为原画减投影，向下为正。mid 是四边均值，span 是近远两个色带中心的间距误差，outer、middle 分别是外界和中界的间距误差，width 为近远平均带宽误差。gap 是 mid 减下沿误差。diameter_pct 以投影带心间距为分母，非中央列实际量到的是弦。各组先在同一曝光内取中位数，再汇总镜头中位数、绝对中位数及绝对 P95。不同筛选组存在交集。
- `scale.csv` 用同一列两条不同直线独立估计 y 偏移随图像高度的线性变化，斜率为两线误差之差除以预测间距，间距至少 55 px。bracket 为两线夹住色带中点，outside 为同侧外推最多 1.5 倍线距，更远的单列 distant。parallel 另限两条线的图像斜率差小于 0.08。mid_left、span_left 为扣除预测偏移和预测间距变化后的残差。toe 只选同时量到下沿的列。带材料名的行合并 bracket 和 outside。外推对线位误差敏感。
- `wall.csv` 用下沿和一条近侧直线作对照，`colour.csv` 用蓝漆弧和近侧直线作对照。两组都不计作两条冰线。`symmetry.csv` 只配同一曝光的一左一右两列，取带心间距残差的半和、右减左的半差，用于识别对横向站位敏感的偏差。`native.jpg` 左图保留原片比例，右图为局部放大两倍或三倍并增强对比度。左侧绿短线为实测，右侧红短线为投影。

### 共同参数试算

重放原有材料身份与正权重。固定连续 PTZ 后，其它材料对靶圈参数的导数为零。仅对受影响的原始、历史、已重绑及增补点建立法方程，固定点保留两个像素分量，滑动点用既有法线。用 3 px 的加权稳健尺度迭代解线性化增量，再对实际三维路径重投。radii 只改中、外半径，plane 增加四个同心轮廓的共同平面位移，height 再增加共同表观高度。增量按 x、y、z、中界半径、外界半径的顺序以毫米写入 `summary.json`。表观高度叠加在各节目原有标线光学平面上，不改变鞋刀接触面。

`material.csv` 按既有材料站位、法线、批次统计未乘权重的像素误差。`trial.csv` 重新求同一列上的曲线交点，按周期处理圆周首尾，所有候选必须在同一批有效列上比较。lost 为任一方案无法复现的列数。通过摘要核对上游筛选结果、配置、代码和各文件，沿用 PTZ 存储限额。该阶段只生成对照，不写入节目登记。

`radii`、`plane`、`height` 均重放全步及后缀 `_2`、`_4`、`_8` 的二分之一、四分之一、八分之一步。所有方案共用同一批原画地址。另以相同曝光、同一半宽比例的两列计算每个方案的 `symmetric_even` 和 `symmetric_odd`。`regressions.csv` 取相机阶段 `limits.material_px` 为检查容差，分别列出整镜 F2、分圈层或来源批次、原画中点与间距三组 P95 增量。up 为有增幅的镜头数，over 为超过容差的镜头数，每组内每镜至多计一次。profile 覆盖四边中点、带心间距、中外界间距与中点到踢脚下沿的距离。每组保留最大增幅及对应镜头和指标。

## 远端冰线、踢脚条与靶圈的左右不对称

`house-ice-contact` 接在 `house-ring-scale` 后面。运行方式见赛事 README。使用上一阶段的原片列、时钟、遮挡及选中的物理相机。赛事文件 `ptz_ice_contact.json` 指定球门线、球门区、待查近侧直线和机位。输出在同级的 `ice_contact`。复用前验证上游摘要、代码、配置和各文件的 SHA-256。

### 远端读数

在已有靶圈列之外，对指定机位的同镜其它曝光增加横向探针。球门线采样沿隐式行投影的切线展开，总宽 192 px，分八段，各段 12 个采样点。排除球门区整个填充宽度和 10 cm 余量、人物、字幕与画面外区域。原生亮度按段求和存放在 `scans`，未通过的地址保留掩码和竞争材料距离。

1. 左右各至少两段可读。两侧独立比较距谷底 7 px 的肩部，平滑标准差 1.35 px。两侧峰值均至少 0.24 亮度级、双肩最小对比大于 0.10，谷底坐标相差不超过 2.5 px。仅计入球门区中心两侧各 1.5 个球门区全宽内的候选。最近其它有限线段须比偏移量再远 17 px。
2. 前后四次曝光内，沿球门线主轴相差不超过 0.24 m、偏移相差不超过 2.5 px 的位置，须有另外两次不同曝光读到。各次曝光使用自己的像素。不同横列不能冒充不同曝光。`far.csv` 的 column 为 −1 时仅提供横向背景证据。其它列可与原四边相配。暗带仍有材质歧义，`without_far` 对照只拿掉本次新增的远侧约束。
3. 同一原片曝光、同一 x，近侧采用上一阶段严格通过的其它冰线。两条控制线相距至少 55 px，实测位置分别超出外圈两侧 5 px。按纵坐标插值估算中点及间距变化。按曝光取中位数后再按镜头汇总。`rivals.csv` 列出指定近线最接近的另一材料及斜率，仅用于解释读数缺口。

### 踢脚条

复查旧黄色半高边两侧各 24 px 的原生亮度和色度。用冰面局部黄度作基底重算降至半高的位置，另求条带两侧相反方向的亮度梯度峰。两峰间距至少 4 px，向冰面过渡必须变亮，局部半高与下沿亮度转折相差不超过 2.5 px。取两者平均作为可见交界，单列保存两种位移、旧读数与蓝压条上沿对照。光学交界受散射、积冰和反光影响。未独立确定被遮住的板底高度。物理接触面始终为 z = 0。

### 试算和验收

- `prior` 从 `lens_depth` 的筛选结果出发。每镜按当前相机的实际结点数重建低带宽 PTZ 增量基。原始和增补观测沿用原精度、固定点双坐标、滑动点法线和既有零精度台账。相机分支 `joint` 在固定场地、镜头畸变、行时长与曝光时刻下，对三轴转动支点和连续 PTZ 求一次稳健增量。新增近线、可见板底、四边及远线按曝光内重复量归一，尺度分别为 1.5、3、1、3 px。端部另加同曝光同半宽比例左右列的间距半差。整步和缩步均重新投影。
- `depth` 把目标机位各镜中点所需的等效高度取中位数，试施于所有节目的所有冰面标线。`lateral` 对每对左右列求消除间距半差所需的最短平面位移，再按曝光、镜头取中位数，试施于共同靶圈。两者均为单因素诊断。
- `pooled`、`guarded`、`balanced` 共同求圆心 x、y、表观 z 和中外两条边相同的半径增量。各层共用圆心，内圈及开口半径保持原值。用同列投影的三维雅可比，分别统计中点、间距和左右半差。第一种对各机位、各指标等权，第二种再限制逐镜线性化绝对误差的增幅，第三种用线性规划同时提高副机中点、间距的平均绝对误差改善率和其它机位逐镜左右对称性的最小改善率。约束使用绝对值的两侧上界。所有场地试算固定相机，和相机分支分别回放。参数单位 mm。后缀数字表示除数。
- `clock.csv` 核对原始整数 PTS、全部曝光和区间中点。`motion.csv` 复测原有运动窗口。`material.csv` 保留逐镜、来源、材料类别、至少 20 条记录的标签以及靶圈各边界的未乘权像素 P95。`trial.csv` 再按同一列与同一条曲线求交。lost 表示未重获的地址数，失去支持即排除。共同参数按 `decisions.csv` 检查支持、旧材料和复测的退步。
- `selection.csv` 仅筛相机。沿用材料和复测 P95 最大增幅 0.25 px、运动窗口增幅 0.10 px。副机还要求可见板底至中点间距、中点和圈距的绝对偏差中位数均下降，端部要求左右半差与圈距均改善。候选通过 `ptz_ice_contact.candidate_camera(view, out)` 显式读取。场地试算、相机候选与节目登记分别保存，未自动组合或替换登记参数。

## 交叉分支与靶圈水平端点复核 — house-ring-controls

`ptz-experiment --stage house-ring-controls --resume` 先复核 `house-ice-contact`，读取赛事的 `ptz_ring_controls.json`，沿用近侧直线、共同靶圈、参考相机、原生 PTS 和既有遮挡。输出放在 `opening_joint/separation/ring_controls/`。局部原片缓存绑定原片、遮挡、几何、物理相机、时钟和采样代码，摘要逐文件登记 SHA-256。运行命令和实测结果见赛事 README。

### 交叉处能读出什么

- 分别求直线和圆弧的两个世界交点。每个交点在图像左右 224 px 内每隔 16 px 沿各自曲线重求固定列交点。每列沿切线在原片取 9 个位置，合成纵向亮度剖面。两侧亮度都高于谷底，且与另一支、同圆另一弧和其它冰线保持间隔才允许作为种子。选手、计分牌和画幅外的点不作读数。
- `crossings.csv` 逐 PTS、逐交点记录两条分支。交点两边各至少两个分离种子，分别估计残差趋势。还要在前后四次曝光范围内至少得到两个其它曝光的支持。复核时要求实测离趋势不超过 2 px，两支实测或趋势靠近到 9 px 内时不重复分配。图中黄为直线、青为弧，实心为直接读数，空心为两侧内插。空心点不进相机求解。
- `brackets.csv` 逐一回查上阶段同列远线和色带四边均可见的地址。用原 PTS 和原浮点列坐标，检查近线与远线确实夹住四边。`direct` 是通过两臂追踪的直接读数。`segment` 是交叉区无法贯通时，在清楚分开的同侧线段上直接复读。它要求距离竞争分支超过 12 px，目标列左右有独立取样，总计至少 3 列、跨度至少 48 px，并有至少两次其它曝光在同一材料位置 24 cm 范围内支持。它不向交点外推。`inferred` 仅作诊断。`outside`、`unresolved`、`not_bracketing` 分别代表区域外、读数不足和未夹住四边。原有其它近线的夹测保留在上阶段，不能和本表简单相加。
- `near`、`far` 是实测减投影的纵向误差，向下为正。`mid_left` 和 `span_left` 为把近远线给出的局部平移与比例代入后，四边中点和近远间距还剩的有符号误差。该计算只检验局部线性关系。

### 从原片独立读左右端

1. 预测外圈水平极值只用于确定视窗、方向和采样间隔。两端分开处理，左端横轴反向。逐行查找从深色印刷到亮冰的上升沿，拟合自由二次曲线。要求顶点两边都有弯回、清晰且未遮挡的边界。顶点横坐标是端点实测值。纵坐标用来查竞争材料，不作为第二条相机约束。
2. 另沿列求暗带上下两侧的半高交点，用局部横坐标对弦长平方拟合，外推到零弦长。此法不使用上一步顶点、模型半径或另一端。两种读法相差超过 8 px，或 45% 到 55% 亮度水平复测不稳定、反向、变化超过 12 px 时记为失败。两法共用同一片原画，第二种只做交叉检查。
3. 检查实测处 7 px 内的竞争材料，要求前后四次曝光内有至少两次同侧复读支持。保留本次读数。只有同一镜头同一整数 PTS 两端均通过时，才计算中心偏差 `(dx左+dx右)/2` 和直径偏差 `dx右−dx左`。向右为正。单端不补齐，不跨时配对。
4. `endpoints.csv` 收录所有窗口和失败原因。仅 `status=direct` 有实测端点 `measured_x`。其余中间值用于排错。`recenter` 是在缓存内把横向窗口原点分别平移四格后，重读结果回到原坐标的最大变化。任一重读失败时留空，不据此筛选原样本。`response.csv` 中 `matched_` 仅比较同次曝光的端点中心与旧左右间距半差反推值。

### 共同场地与连续相机

- 固定相机分别检验四种几何假设。`centre_only` 只用每镜双端中心的中位误差估计平面位移。`balanced_2` 复测上轮半步。`coupled` 在原四边中点、间距、左右半差基础上加入单端，按机位及测量类别均衡加权，逐镜限制误差增幅。`direction` 用线性规划求一个各坐标绝对值不超过 1 mm 的共同方向，最大化各镜双端中心、直径及各机位其它指标的最弱归一化改善量。后缀数字表示除数。场地增量依次为圆心 x、y、表观 z、中外半径共同增量，单位 mm。所有候选都重新求切点及固定列交点，原有观测按原身份回放。
- 固定场地分别试算转动支点和连续 PTZ。`prior` 为 `lens_depth` 筛选版，`previous` 重现上一轮入选的相机试算。`joint` 加入直接分支和横向端点，每种材料在单次曝光内按样本数归一。端点仅约束 X，测量尺度为 4 px 与两种读法之差的平方和开方。保留原始权重和旧零精度台账，无留出。按每次曝光与区间中点复查时钟和轨迹。
- `decisions.csv` 按几何方案记录原材料及直接读数 P95 增幅超过 0.25 px 的镜数。`selection.csv` 独立筛选相机，沿用 0.25 px 的材料和 0.10 px 的运动容差。要求有支持的新分支、单端及双端中心绝对误差中位数下降，副机还保护可测的四边中点、间距和踢脚间距，端机保护可测的左右半差与间距。候选保存在 `solution/candidate/`，用 `ptz_ring_controls.candidate_camera(view, out)` 显式读取。共同场地候选与相机候选分开试验，均不改登记。


## 回放补点与焦距、画面位置分离 — house-ring-transfer

`ptz-experiment --stage house-ring-transfer --resume` 先校验 `house-ring-controls`。从赛事目录读取 `ptz_ring_transfer.json` 和前级配置，在 `opening_joint/separation/ring_transfer/` 输出复测表。基准使用 `lens_depth/selected` 的物理相机和原有标线平面。相机变动仅供对照，保留原登记。

### 从回放取样

- `proxy.csv` 记录低清代理片上的沿条和两类广告模板得分。初次生成按赛事设置的整数 PTS 间隔扫全片，核对代理片、全场原片和两个时基。初选窗口、起始姿态、连续段分组及人工查看原片后划定的遮挡框在赛事配置中保存。重放核验候选表哈希和每个锚点，不重新选择有利窗口。按全场时间映射排除所有登记节目、旧角区与边缘运动窗口，再检查新增窗口互斥。PTS 只在各自原片中唯一。
- 用两处广告确定相对坐标。把圆徽中心定在 288，右侧字标中心定在 478，在围挡上方独立读背景立柱。用已知机位的画面验证相位分离，见 `witnesses.csv`。回放中只有原画广告支撑、立柱位置和亮度方向都达标的窗口才进入端点复核。遮挡或追踪失败保留在 `windows.csv`。其中 `admitted` 表示机位通过，`tips` 才是端点数。每次曝光的支撑情况见 `checks.csv`。
- 用参考副机的整套参数和广告的有向边缘重新定位连续 PTZ，计入逐行读出。每次曝光至少 120 条读数、两个各至少 14 条读数的不同广告，总跨度至少 700 px，绝对残差中位数至多 2 px。横向法线占优的读数至少 20 条且跨度至少 460 px。F2 不参与回放相机定位。端点沿用上一阶段的逐行外沿、竖弦外推、邻近材料竞争和相邻原生曝光复核。弱定位曝光不参与相邻投票。
- `scans/` 保留压缩亮度采样和广告观测。`attempts.csv` 保留最终遮挡框下的每次尝试及失败原因。`masks.csv` 单列复核遮挡前的旧尝试，不重复计入。`native.jpg` 左侧为原始亮度，右侧同位置提高对比度，橙、绿、蓝依次表示预测切点、逐行实测、竖弦外推。标为 Before masking only 的图仅展示初筛问题。

### 区分画面位置、变焦与运动

- `points.csv` 每行对应一个直接端点，横向误差 `dx` 为实测减预测，向右为正，单位 px。`chord` 是同一小块像素的第二种读法。广告的 `prior_print_x` 使用横向法线占优的有向残差。附近 325 px 内最近且通过材料间隔检查的近侧直线只报告竖向 `line_dy`。只有两端指向同一条线时才报告线差。`pairs.csv` 只配同一原片同一曝光的左右端，中心为两端平均，直径取右减左。
- `refit` 固定同一批广告地址在原机位重解，`timing` 只换读出时间，`alternate` 换完整机位参数。节目原有读数在两套统一副机参数下分别只用广告重解，同一曝光均满足定位支撑才标记 `wall_ok`。比较使用相同原片实测位置，在新相机上重新求三维投影切点。节目原有读数和回放采用各自原生时基，不按帧号互换。
- `matches.csv` 只比较同一物理端。按焦距差不超过 3%、横向相隔至少 300 px 检验位置，按横坐标差不超过 90 px、长焦至少为短焦的 1.15 倍检验焦距。两类都要求纵坐标差不超过 65 px。按被控制的两项差异排序，单项比较内每次曝光最多用一次，不按误差筛选。`within` 是同镜或同回放段，`across` 跨段。`common` 为统一参考副机的回放和合格节目读数，`common_motion` 另要求切点水平速度差不超过 250 px/s、对数焦距速度差不超过 0.1/s。速度取基准相机的投影导数。
- `contrasts.csv` 的位置差按右减左，焦距差按长焦减短焦。`*_balanced` 先在每对连续段内取中位数，再跨段对取中位数。配对数与段对数分别记录，不能把连续曝光当作独立镜头。额外的 `*_10k` 将每条误差乘以 10000/fx 后再作差，仅供比较相同角误差在不同放大倍率下的表现。
- `slopes.csv` 在每段每端去均值、每段等权，同时估计横移 500 px、焦距乘 1.2 和纵移 100 px 的关系。带运动的版本另计横向速度和对数焦距速度。`lo/hi` 是每次去掉整段后重算所得极值，用于检查结果是否依赖某段，原节目相机验收始终零留出。集中在小画面区域的线性斜率不用于全画幅外推。

### 物理回放

- `broadcast.csv` 在广告约束下消去局部 PTZ 增量，仅用回放的实测端点提出共同物理增量。每个连续段共享权重，用上一阶段的两种端点读法差异降低不确定样本的影响。试验包含随变焦改变的入瞳系数、径向及切向畸变、联合项、沿联合方向放大到一次先验尺度的压力测试，以及水平支点的全步与缩步。增量见 `summary.json` 的 `changes_si`，长度以米计。
- `clock.csv` 对照全部节目和原观测台账。所有副机镜头都试用同一增量，在全部有效原观测、新分支和端点上计算对应的连续 PTZ 一阶补偿，保持原解为零增量基准。逐曝光与中点核查时钟和轨迹，重新投影每个材料地址并重算固定列交点、横向切点。其它机位按原相机重放。详见 `material.csv`、`motion.csv` 和 `trial.csv`。在 `decisions.csv` 中分别统计材料、直接复测、运动超过既有增幅上限的镜数，并检查双端中心、直径、四边间距及踢脚间距是否一起改善。
