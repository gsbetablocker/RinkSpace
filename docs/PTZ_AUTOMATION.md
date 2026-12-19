# 自动重建和统一验收

入口是 `ptz-reconstruct`。赛事目录中的 `ptz_batch.json` 锁定场地、安装、参考节目和节目清单，`ptz_acceptance.json` 锁定历史相机与原片上的回归样本。运行目录由 `AssetStore` 解析。批次只生成工作版相机和验收记录，不替换登记参数，不导出整片视频。

## 运行

在仓库根目录用 PowerShell 执行。全量无人值守验收使用 `freeze` 和从未用过的输出名。下例要求批次目录及所有节目目录均不存在。复用旧结果时另选 `batch-report`，并显式指定当时的输出名。

```powershell
$env:PYTHONPATH = 'src;.'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$event = 'events/ankara_2026'
$job = "$event/ptz_batch.json"
.\.venv\Scripts\python.exe -B -m rinkspace ptz-reconstruct $job --stage freeze --workers 4 --output independent_next
```

单独复演历史基准、重算现有批次报告，或指定一套新节目从已确认分镜开始。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace ptz-reconstruct "$event/ptz_acceptance.json" --stage benchmark --workers 4
.\.venv\Scripts\python.exe -B -m rinkspace ptz-reconstruct $job --stage reference --workers 4
.\.venv\Scripts\python.exe -B -m rinkspace ptz-reconstruct $job --stage batch-report --output independent_next
.\.venv\Scripts\python.exe -B -m rinkspace ptz-reconstruct $job --stage auto --programme nayeon_ko_sp --workers 4 --output standalone_next
```

- `freeze` 将本次执行的完整 Python 包保存到数据盘 `qa/ptz_acceptance/snapshots/<批次>/`，让遮挡检测、重建和复验进程从同一份源码加载。记录实际运行的源文件、清单、存储配置、原片、场地和登记相机的 SHA-256，在重建前后及比较后核对。先运行原有回归，再校验历史复演，最多同时运行三套节目，`--workers` 指每套并发数。每套从确认机位完整执行 `auto`，禁用导航缓存。任何节目失败都会保留日志并继续其他节目。全部完成后再做三版同地址比较和低可信报警复测。查看 `freeze.json` 时，`finished` 记录七套冷启动是否完成，`compared` 记录完成比较的时间。验收目标另查 `comparison.json`。
- `reference` 按 `ptz_regressions.json` 绑定的历史相机、旧自动版与旧输入重新解码。固定阳性和正常对照来自旧版双端及弦线读数。整圈独立命中单列，缺失任一原有合格双端地址均判回归失败。参考集与低可信对照保存在以清单哈希命名的目录中，复演与拟合分开。
- `batch` 先复演历史错误。通过后按清单逐节目执行 `auto`，一个节目失败时记录错误并继续其余节目。部分批次返回非零，报告标明未完成项。`batch-report` 只核对现有结果、汇总复测记录并重新生成小图对照，需要相同基准清单的通过记录。
- `auto` 包含 `cold` 和 `loop`。前者从原片、分镜和其他节目参考视图出发，建立遮挡框、局部匹配、连续轨迹、观测与共同安装约束。后者从冷启动的联合解出发，在完整镜头上诊断、修复、重新解码、选版和回退。相同签名下中断可续跑 `loop`。若冷启动在输出不完整的相机目录时中断，保留失败版本，换空闲输出名重算。
- `--from-navigation 旧输出名` 只供同一节目恢复内容可核查的遮挡框、参考视图、原片运动和特征匹配。结合 `auto` 或 `cold` 和新的 `--output` 使用。目标节目的旧相机、旧观测包、求解结果和选版决策均重新计算。`runs.json` 记录本批次各节目实际选用的目录和重试原因。
- `all` 保留既有单节目和视频流程，详见 [单节目说明](PTZ_RECONSTRUCTION.md)。自动批次拒绝单镜、按机位截取、载入旧登记读点或变更标记深度。原始整数 PTS 和原生时基贯穿导航、拟合、报告。上下文帧只作导航，处理区间内所有原始观测入拟合，留出为零。

## 回归范围和证据

固定相机回归从原片重新测量。阳性、正常对照、材料标签、原生 PTS、旧状态和哈希保存在赛事清单。整圈命中必须在相同镜头、同一内外带、相同 PTS 有成功读数和持续报警。其他材料出现报警不抵消漏检。Jurka S10 的旧相机 `fit_1213d` 有 16 个 F2 外圈阳性，整圈必须独立命中全部 16 个。旧版 11 次 `clear` 也受测试保护。

其他靶圈标签采用双端与弦线同向复核。双端读法与这些标注共享证据，报告把整圈独立命中和双端补充命中分列。误报率只在冻结的正常对照上统计。历史复核规则按原相机和旧信号复演，另列为一致性检查。新轨迹只在相同原片位置复测，旧错误不会自动转成新轨迹的真值。

| 已接入的能力 | 原画证据和使用方式 | 限制和停止条件 |
|---|---|---|
| 跨节目定位 | 参考库排除同节目和同原片。重复图案在首尾产生异常跳变时，先用相邻两处定位和实测运动核对备选 | 缺测时不越过断点。候选全部不合理时只允许两组更强且相互一致的邻近定位支持回推。传播区间每次至少 16 个对应，帧间中位误差峰值至多 1.5 px，P95 不得上升 |
| 围挡、文字、笔画 | 扫描蓝色过渡与踢脚，分别保存同图像分区的模板读数、笔画残差和局部变化 | 模板、笔画、短边和旧拟合数据分开登记。文字与笔画矛盾时保留二者，转自动复测 |
| 冰线、靶圈与近远弧 | `ptz_grazing` 识别符合赛事视角和焦段策略的冰线及色带。`ptz_ring_check` 和 `TipScan` 分别读取整圈和双端。各机位按场地声明扫描靶圈 | 独立于已有取点的材料列表，仍受投影搜索范围、分辨率、遮挡、HUD 和赛事定义限制。缺测记录原因，不能算通过 |
| 材料辨认和补测 | 竞争图案、交叉、极扁圆、弦线方向及端点一致性检查。可复核的新增冰面列和双端读数作为补充约束，保留原始观测 | 双端、整圈和弦线须同向且一致才允许进入修复。整圈单独报警仍保留，不单独拖动相机 |
| 运动与连续 PTZ | 逐区间核对背景位移，测量慢漂和分区方向反转。候选包含全镜运动修复、局部控制点修复、补测拟合和受限快速修正 | 不跨切镜。帧间中点用分子和分母保存，曲率来自模型。绝对位置严重失锁时阻止导出 |
| 共同场地 | 按节目与机位聚合双端、弦线、整圈相符的圈心观测，用投影雅可比检查单一平移方向 | 仅用于决定是否值得联合试验。场地平移、重标印刷半径、冰层散射、镜头和读出参数研究保留在实验入口 |

## 上游诊断与局部修复

导航保存每轮各曝光请求步长与限幅之比、首尾到最近可信绝对定位的间隔和实测运动误差。单次跳变与连续超限分开。出现下列任一情形就检查受影响路径的背景对应。第一种是连续至少三个帧间误差超过 3 px。第二种是误差峰值至少 6 px，且定位缺口至少九个曝光或末轮仍在限幅。重算需要路径上各间隔至少 16 对。重算后用全部背景对应验证，须消除原有严重跳变，峰值与均方误差下降、P95 不增加，且原有可信定位变化不超过 2 px。缺测、未继续改善或达到根据未解释运动计算的重试次数时停止，保留原版。成功后重新阅读材料、联合拟合并完成全镜复验。

导航结束后，用每次曝光的中心、首末行和帧间中点检查实际焦段。若传感器范围的畸变雅可比下界低于 0.35，保存原导航，在该物理机位完整焦段上重新约束径向畸变系数，重算整台机位所有镜头的定位、运动与端点判断，再次检查投影。只允许一次整机重算。仍不合格则报告失败。联合拟合也拒绝让镜头重新进入失效范围的步长。旧观测包跨相机重投影如果有无效行，对应的全包 P95 留空，记录行号和原始 PTS。

局部解依据轴向分别汇集围挡上下沿、冰线、模板与靶圈端点。同一物理标识的多个笔画或上下沿只投一票。至少两类独立材料同向，异常在相邻曝光重复且通过身份和遮挡检查，才能加入对应方向的增量绝对约束。靶圈横向因子还需同曝光双端、弦线、整圈相符。单侧直读及整圈单独报警保留给复测。已在拟合内的列可佐证方向，避免重复加入同一证据。原始行都保留正权重，冲突行按同材料、同曝光的实测分歧调整，固定行权重受保护。

系统逐项记录材料、方向、整数 PTS 区间、样条控制点范围与实际调整。用同一批背景对应检查导航、联合解和后续拟合，退化时将出错时段及相邻运动纳入局部重算。绝对修正有平滑过渡，保留停顿和切镜边界。首轮按比例试算，候选引入损失时隔离冲突区间再试。对同一原始站点，父版已经存在且本次未扩大的超限继续留在账上，允许试算不相关的时段。原本合格位置越线或旧风险扩大仍会拦截。既有偏差不会因局部接受而从发布检查中消失。

随后由 `ptz_local_fit` 在同一机位模型的连续控制点上求解。围挡需要两套采样均有读数及相邻原片曝光的独立方向支持。按每次曝光的目标位移和实际投影限制解带不等式的稀疏二次规划。主网格要求整窗收回，补充网格约束退化并单独记录剩余超限。联合步失败或未收回整窗时，按控制点作用域和帧间窗口拆开，分别尝试局部重算与加强横向、焦距约束的解。每次都从已选父版求增量，保留全部原始行与背景运动。广告分区须在原始站点对齐局部笔画、图案和整体读数。靶圈即使有替补网格轮廓，也需要同曝光真实双端及弦线。两类补测均须另一层材料佐证、相邻时刻重复，先做局部试算，通过预检后整镜重读。

## 选版和负担统计

所有候选共享同一冷启动联合解。局部增量同时对照冷启动和当前父版，合格候选按完整恢复窗口数、超限幅度净收益、恢复地址数和运动误差择优。先检查全量读点、材料局部和连续运动。已发生退化的候选提前淘汰。通过初筛的候选须重新读取原画，核对相同材料和原始时刻。全体及各层残差 P95、RMS 的退化容差分别为 0.25、0.12 px。单材料连续 3 次曝光的明显退化、单次大幅跳变、丢失超限证据、新的持续报警、运动尾部或可用支持恶化会触发拒绝。保留所有试验判定和失败原因。有限候选用尽后选取通过约束且有可靠收益的版本，无合格候选则保留原解，未解决项继续登记。

- 选版率按尝试过修复的镜头统计。窗口修复率的分母为初版有逐地址独立观测可核对的报警窗口，分子要求所有原超限地址均有可比复测且低于阈值。部分改善、丢失、缺少独立量测和新超限分开统计。窗口可以重叠。
- 报警工作量按同一节目、镜头内实际重叠或连续的区间合并，不跨过静默曝光。另列同一时刻双端与弦线同向、整圈反向且绝对值均至少 8 px 的待裁决区间。不能用方向冲突数代替全部未解决问题。短促笔画、仅拟合内残差和覆盖缺口进入自动处理清单。
- 优先级使用超限严重度、覆盖节目数、镜头数、时长和重复出现的区间数。排序只影响排查顺序。共同场地试算先按镜头取中位，再按节目与机位等权。要求所有节目有支持、至少两个机位、矩阵满秩且条件数不高于 20，各机位中位绝对偏差均改善且 P95 无退化，才将该项标为值得联合验证。

### 最后一次局部回退

若选版后仍出现小幅新增超限，程序仅在受影响的原片时刻额外尝试一次局部回退。用精确细分把候选和首版放到相同的三次样条控制点上，保留对应读出行和运动区间，向两侧各用 0.1 秒逐渐恢复改动。初始证据重新解码后必须逐地址一致。新候选再次通过全部材料、运动和原画验收后，还须满足以下条件。

1. 没有新增越过阈值的同地址读数。
2. 保留上一步所有已恢复的读数，超限总量的改善不减少。
3. 报警曝光数不增加。

若额外候选会丢掉已有收益，保留上一步合格版本，并将其剩余新增超限逐项列入 `address_changes.csv`。存在实测停顿时，补测拟合先将时间样条细分两次，为相邻曝光中心保留独立支撑。控制量维数和原片时钟保持原样。

批次用双端、弦线和整圈相互核查，幅值不一致在 `disagreements.csv` 单列。几何试算先对不同带分别测算，再让同一靶圈内外带共用位移。每个机位与每条带分别计分。任一机位退化时保留原有几何。

## 查结果和追溯

所有路径相对于数据盘的 `events/<event_id>`。每次运行保留原始读数、失败候选和可复原的首版。中间原片条带只驻留内存，批次页每个节目只输出一对原画及投影 JPEG。

| 路径 | 内容 |
|---|---|
| `qa/ptz_acceptance/ptz_acceptance/` | 基准统计、固定地址标签和历史复演 |
| `qa/ptz_acceptance/<批次>/index.html` | 离线汇总、七套节目原画切换、指标和明细链接 |
| `programmes.csv`、`shots.csv`、`trials.csv`、`repairs.csv` | 工作版相机路径与校验值、逐镜覆盖、候选退化和逐报警修复状态 |
| `units.csv`、`local_attempts.csv` | 原有局部窗口及后续约束求解的读数范围、投影缺口、预检与整镜复测结果。合并两表按节目、镜头、原因、材料、`alarm_first`、`alarm_last` 去重。独立试算的收益不能相加 |
| `protection.json`、`incumbent/lineage_shots.csv`、`incumbent/lineage_changes.csv` | 旧风险回放、上轮选版在相同原片地址的新增严重退化与超限缺读。存在上轮后选版时，用签名清单核对其父版和最终相机，仅在验收中读取 |
| `progress.csv`、`address_changes.csv` | 按输出名汇总已完成批次及实际可比范围，逐位置追踪超限与恢复。比较时核对节目范围、场地和基准清单哈希 |
| `issues.csv`、`priorities.csv`、`manual.csv` | 每条问题、跨节目排序及方向冲突区间 |
| `revisit.csv`、`paired_centres.csv`、`geometry.csv`、`shared_centres.csv` | 相同位置复测、双端与整圈证据、单带及内外带共同平移试算 |
| `programmes/<节目>/<运行>/export/camera.npz` | 最终工作版连续相机、时基及冻结场地绑定 |
| 同运行目录的 `automatic/` | 选择原因、首版和各候选、逐曝光及帧间验收、复测原始量和拒绝原因 |
| `freeze.json`、`runs.json`、各节目下的 `auto.log` | 冻结哈希、进程参数、起止时刻、返回码与逐节目运行日志 |
| `upstream.csv`、节目目录的 `upstream/navigation.json`、`upstream/lens.json`、`automatic/sNN.json` | 导航限幅、末端缺口、重算前后误差与原版摘要、联合拟合退化、局部重算和回退原因 |
| `upstream/before_lens/`、`upstream/repeated/` | 重算机位的初始和后续导航证据，原始锚点、逐次限幅及传播状态均保留 |
| `three_cameras.csv`、`motion_stages.csv`、`severe_local.csv` | 历史登记或工作版、旧自动初版、本轮自动初版与终版。固定旧观测包重投影的 P95 单列。逐项比较使用同位置同材料的原片读数，跨包时剔除非同观测的逐曝光拟合 P95 |
| `fixed_repairs.csv`、`comparison.json` | 旧自动初版的逐窗口比较，以及本轮初版的单独统计。缺测、未修复、部分和完全修复分列 |
| `ring_support.csv` | 整圈报警地址、端点数、同曝光合格双端数、拒绝原因 |
| `verification/verdicts.csv`、`verification/visits.csv`、`decisions.csv` | 低可信读数、同源连续区间及优先人工裁决项。旧对照读数保存在参考目录的 `controls/` 中 |

### 解释复测和负担指标

广告复测在原有轮廓点之间追加采样，复核遮挡、邻近竞争材料、局部笔画、整幅轮廓及文字模板。变化量沿用原来的回看端点。判定要求报警区间内每次读数及相邻曝光均可核对。复测不能撤销原报警，也不能把曝光数直接当成窗口数。

- `resolved` 仅记录在修复表中，要求固定地址全部恢复。误报不计入修复收益。
- `false_alarm` 表示原相机不动，补测读数及文字与整体图案持续一致且处于小偏差区间。
- `pending` 表示遮挡、缺测、支持不足或方向不稳定。仅拟合残差的报警无法仅凭较小补测撤销。
- `confirmed_open` 表示补测支持偏差仍在，留给下一次自动修复。已确认但尚未修好的问题单独计数。
- `conflict` 表示同一报警持续至少三个曝光，独立原画证据在阈值外方向相反。与靶圈方向冲突一起列入优先裁决清单。

`direct_visits` 使用原有直接证据区间口径。它包含待自动处理项，不能用人工清单行数代替。比较向量名中的 `history` 代表锁定的历史相机，`baseline` 是旧自动初版，`previous` 是旧自动终版，`initial` 与 `final` 是本次冷启动和自动选版。历史轨迹只参与复演与比较。具体节目不以逐镜挑选历史最优值作为起点。

## 靶圈的独立复测与共同场地试算

已有工作版可用同一入口做旁路检验。以下命令读取 `--output` 指定的已完成运行，结果写入数据盘赛事目录的 `qa/ring_audit/<运行名>/`。单节目配置在运行名前加节目名。保留原始选择、相机和场地。首条命令只执行一次，已有 `inputs.json` 时从第二条继续。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace ptz-reconstruct $job --stage ring-audit --output auto_1217_l3 --workers 5
.\.venv\Scripts\python.exe -B -m rinkspace ptz-reconstruct $job --stage ring-report --output auto_1217_l3 --workers 5
.\.venv\Scripts\python.exe -B -m rinkspace ptz-reconstruct $job --stage ring-trial --output auto_1217_l3 --workers 7 --ring-houses ice.F2 ice.R4
```

1. `ring-audit` 逐镜核对导出相机、工作版测量包、场地、原片、人物遮挡和整数时钟。覆盖整带检测器尝试过的所有位置，含失败和无报警位置。两种读法只取原先的投影搜索范围。上下弧法拟合竖直弦长平方与横坐标的二次关系。双端法按五种高度测 35%、50%、65% 的亮度过渡，用成对位置分开估计横移和宽度。存在竖弦解时用弦中点校正横切高度。两法共享原片和投影，不能当成统计独立样本。各节目 `readings.csv` 中的 `sample` 对应同镜 NPZ 的 `frame_path`、`edges` 和 `cuts`。空读数始终保留。
2. `ring-report` 对能测得双端的报警重做原整带拟合，要求先复现原位移及模糊宽度，再只固定横向模糊量。历史基准用原基准相机另跑。横移证据要求连续三个曝光双端及竖弦都同向达到 8 px。宽度线索要求两种双端测法连续三次同向达到 12 px 且彼此相差不超过 6 px。宽度线索和疑似误报仅用于复核，不自动增删原报警。见 `summary.json`、`materials.csv`、`independent_windows.csv`、`alarms.csv`、`blur_comparison.csv`。
3. `parameters.json` 和 `station_effects.csv` 给出五组试算。共同圈心用场地 XY 毫米增量。半径试算另加内圈、外圈半径毫米增量，同心的另外两条边界只平移。双端拟合与局部弧线拟合分别执行。镜头试算按物理机位共享主点横坐标及一阶径向畸变的常量和变焦项，参数依次按 `head_scales` 中 cx、cx_zoom、k1、k1_zoom 的尺度计。联合试算对局部弧线和双端的误差按各自初始量归一，保护原误差小于 2 px 的局部读点，线性预测留 0.2 px 余量，最终以原生非线性回投计数。各候选都保持相机轨迹及原材料站位固定。`gained` 和 `lost` 以 4 px 为界，`degraded` 计从低于 2 px 到至少 4 px 的读点，`severe` 计从低于 2 px 到至少 8 px 的读点。两列为逐点诊断，原有连续退化检查独立保留。
4. `ring-trial` 仅在内存中改动指定靶圈，按候选投影重新从原片查找整圈、双端和低掠角冰面读数。复核量仅替换这些材料的 `ring_contour`、`ring_tips`、`ice_offset`、`ice_vs_blue`，其余原报警原样保留。`trial/summary.json` 的 `measured` 只合并本次实际读到的报警与未改项，`with_missing` 再计入原报警缺读，`full_windows_only` 还保留所有未逐点恢复的原窗口。`fixed_windows.csv` 中 `lost` 表示至少一个原报警读点丢失。`corroborated.csv` 另要求原整圈或端点报警全窗在新双端及弧线测量中横移均低于 8 px、双端宽度差低于 12 px。此处未重建相机，也没有改写原批次全材料、双网格和帧间验收。

## 新节目单独验收

单节目用完整的 `ptz_reconstruct.json`，另取一个新的 `$tag`。先核对原片、场地和机位确认记录。冻结版运行时不引入本节目的已拟合相机。已有自动结果时只执行第二条，`$tag` 指向实际完成的运行。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace ptz-reconstruct $job --stage auto --output $tag --workers 6
.\.venv\Scripts\python.exe -B -m rinkspace ptz-reconstruct $job --stage transfer-check --output $tag --workers 3
```

`transfer-check` 复用或执行 `ring-audit`，核对选择记录、源文件签名、导出参数、导航投票、观测包和原片曝光及帧间中点。它要求与本次自动重建相同的求解代码。结果落在数据盘 `qa/ring_audit/<节目>_<运行名>/transfer/`，只读原版相机。

- `summary.json` 中 `before` 是同次联合拟合后、自动选择前的复核量，`after` 是最终复核量。直接复核按镜头内相邻的实测报警曝光合并。无场地观测的曝光在 `frames.csv` 的 `observations` 为零。原报警、低可信、帧间检查和缺读保留在各自的记录中。
- `grids.csv` 保留原读数和重新采样的两组结果，围挡采用 0.089 m / 53 px 和 0.051 m / 37 px，冰面在原列之间偏移 15 和 45 px。冰面仅复测已有投影分支。相同材料连续 5 次曝光，两组同向且都达到 4 px 时记一段。靶圈按上节的双端和竖弦规则复测。
- `windows.csv` 的 `same` 按同镜、同材料、同报警种类和同 PTS 比对。`covered` 计同一时刻已被任何直接报警覆盖的曝光。`outside` 是原清单遗漏的复测线索，其中标为正常的数量在 `clear_outside`。宽度单列，不纳入 `verification.additional`。不同读法共用原片和投影，跨网格重复只能说明读数稳定，推算检出率仍需另行标注。所有这些检查均不参与自动选择。
- `frames.csv` 的 `left_direct` 只表示离开实测报警清单，仍应查看 `status`。对初次求解时已报警、自动选择后已解决的围挡和冰面绝对偏差，`repairs.csv` 的 `grid_verdict` 要求换两组采样后每次曝光都可读且都小于 4 px。缺读和仍超限分别记为 `missing`、`over`。
- `motion.csv` 按原片相邻曝光记录背景运动，`patches.csv` 保存通过往返检查的图块。取投影广告上的分散纹理点，在下一帧以原图位置为中心搜索 79×61 像素图块，水平和竖向范围分别为 ±230 和 ±96 像素。两次相关系数都须达到 0.85，往返误差最多 1.25 像素。再与连续相机预测的同一广告点位移比较。少于 5 个点或横跨不足 600 像素记为 `sparse`。至少三分之二的差向量达到 1.5 像素、且与中位向量的方向余弦不低于 0.8 时记为 `repeat`。至少三分之二低于阈值记为 `below`，其余记为 `mixed`。图块检查只评价可见广告的帧间运动，不能验证绝对位置或没有广告的区域。
- 沿长直边的滑动也能获得很高的相关系数。保留上述全部状态，另用 `texture_state` 标示双方向纹理复核。图块灰度先以 1 像素标准差平滑，取两个方向的 Sobel 梯度，计算二阶矩矩阵的最小与最大特征值之比。前后两幅均至少为 0.01 时重用相同的分布、数量和偏差标准再判一次。`patches.csv` 的 `axis_ratio` 为两幅中较小者。这是复测诊断，不改变原求解或自动选择。
- 另从相同候选位置先按双方向纹理强弱排序，使用 9×9 灰度小样梯度二阶矩的较小特征值。与对比度排序分开选点，同组横向间隔至少 90 像素。两组都只看当前画面选点，匹配时不用相机预测位移。新选点仍需通过往返和双向纹理检查，按相同规则计算 `preferred_state`。两组同一位置只匹配一次，`selection` 分别记录 `contrast`、`texture`、`both`。入口同时输出各列，保留分歧。

## 连续相机联合求解对照

对已完成 `auto` 和 `transfer-check` 的同一单节目运行。每个新试验使用一个新名字。相同输入、代码和方案可以用原名接续已完整写出的镜头。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace ptz-reconstruct $job --stage motion-trial --output $tag --trial-id joint_a --workers 4
.\.venv\Scripts\python.exe -B -m rinkspace ptz-reconstruct $job --stage motion-trial --output $tag --trial-id spatial_a --motion-profile spatial --workers 4
```

- 起点为已选相机。固定场地、实体机位、镜头、材料位置、原片 PTS 和时基。每镜共同求解连续摇移、俯仰和焦距增量。所有原观测参与拟合。原片背景匹配和广告图块使用两次曝光各自的行时刻。图块只约束相对位移，双向纹理弱的点降权保留。冰面和围挡要求原读数达到 4 px 且两组复采都在同方向达到 3.5 px 才主动拉回。未被选为目标的有效读数仍用于保护。
- 默认试验中，`joint` 和 `control` 仅相差广告图块的相对位移项。两者都有原始背景运动约束。`protected` 从同一基线起算，锁住前者发生局部退化的时刻及覆盖它们的样条控制点，在有收益或运动证据的区域重新求解。`flow` 只在有运动证据的附近求解，保留原始位置及保护约束。没有触发条件或零增量的镜头沿用基线，参与全片统计。
- 两个保护方案同时约束原来低于 4 px 的读点和帧间 1/4、1/2、3/4 时刻的轨迹。相机控制量的单轴增量限于 ±22 像素等效量。初步选取后在原片重新读围挡、冰面、广告和靶圈，并逐条重投影原观测。将中点偏离线性插值超过 2 px 且比原轨迹增加超过 0.25 px 的帧间记作风险。帧间弯折是模型量。
- `spatial` 对照加强空间目标，按曝光原观测数 N 把该曝光目标总权重从 3 改为 3 + 0.34 N。两组都启用保护上界，在同样的证据时段上直接求解。`native` 的增量按原曝光间距布置，`fine` 的增量至少每个曝光间隔布置四份，采用相应的差分平滑系数。原轨迹按三次样条精确细分，原始观测、阈值与时钟不变。
- 数据盘 `qa/ring_audit/<节目>_<运行名>/motion_fit/<试验名>/` 中，`binding.json` 绑定输入与代码，`automatic/` 保存逐镜候选、原片复读和退化记录。`intervals.csv` 用同一批图块重算预测残差。`repairs.csv` 按原材料、原时刻比对，只有完整窗口逐点重读且全部回到线内才记作 `resolved`。原窗缺读、部分恢复和不可比都计入保守清单。`shots.csv` 与 `report.md` 分列直接复核、全部检查、正常、低可信和退出去向。
- 通过既有原片选择且无原读点从 4 px 内越线的候选再换两组网格和重新选广告图块复测。原投影退化、新报警、原正常状态丢失、附加网格越线或新增一致运动偏差均阻止入选。按镜头择优汇总为 `selected`，有入选时写出独立的 `candidate.npz`。直接复核减少时仍须核对低可信是否增加、正常曝光是否净增和全片剩余工作。入口不修改工作版、登记参数及视频。

## 跨机位和焦段的冰线几何对照

输入为已完成 `auto` 的单节目，以及同一场地、其他节目的批量 `ring-audit` 运行名。工作版、登记相机、场地参数和接触面全部保持原样。直接使用节目作业的 `wide_lines`，不接受单镜或单机位筛选。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace ptz-reconstruct $job --stage material-geometry --output $tag --geometry-reference $batchTag --trial-id geometry_a --workers 4
```

- 在数据盘 `qa/ring_audit/<节目>_<运行名>/cross_geometry/` 留存原始测量、时钟、相机、掩码和场地绑定。相同的来源与读取代码可复用整镜采样。试验目录的 `variants.json` 记录两组几何，`automatic/` 留存重投影、原片复采和逐条退化。不同来源使用独立的工作运行名。
- `matched.csv` 按机位、冰线、世界 Y 每 2 米和焦距每 1000 像素分组。每次曝光至少两个原始冰线点，围挡上沿从同一曝光最邻近的有效列配对，最大距离 110 像素。列出曝光等权及镜头等权中位数。相同冰面位置可对应不同围挡区段，表中同时记录围挡 X。
- `columns.csv` 只用原检测接受的列，在同一原片列用沿局部斜率对齐的三条亮度带，半高和梯度双边中心相差不超过 1.5 像素。另取蓝条外缘与固定广告下沿。按曝光、材料、面板分别统计，少于三列留空。符号均为实测减预测，向下为正。`aligned_*` 用同一面板上相隔至少 480 像素的两个词估计平移、旋转与等比缩放后，再计算各自切线截距。缺字、缺读保留为空。
- `optimistic_*` 是对线位修正能力的局部估计。允许每条线两端分别横移、升降。只约束原法向残差绝对值小于 4 像素的滑动读点，冻结法向并线性化，每个查验点可独立选择最有利的可行顶点。正式比较用完整非线性重投影。
- `pooled` 用所有来源估计每条线两端的横移。`relative` 使用目标节目原观测和额外同列冰线减上沿残差，另解一项非正的共同表观高度。各材料按镜头和曝光平衡权重。两组都从同一正式相机重放全节目，固定原始站位，核对非目标投影、时钟和运动，重新读取原片。
- `shots.csv`、`totals.csv`、`summary.json` 对照实测复核段、曝光、全部检查、低可信、原窗口保留量和退化数。未完全修复的原窗口在保守清单里整段保留。原读点越过 4 像素、原正常曝光降级、新报警或材料保护失败都会阻止进入后续候选。入口只做试验，不发布参数。
- `confirmed` 要求同一镜头、冰线和面板至少连续 5 次曝光，原列冰线分别对上沿和广告同向偏离至少 4 像素。任一条件缺失即断开。按 PTS 去重，`risk_false_exit` 统计退出直接复核后仍有此类持续偏差的曝光。`guarded_exposures` 和 `guarded_visits` 是在每组原复核清单上并入持续偏差、保留原先有证据而后续缺读的曝光后重算的工作量。只在可复测处增加证据，不替换原检查。

## 跨镜头共享物理相机的三组对照

使用已完成 `material-geometry` 的同一单节目工作版，`--calibration-baseline` 指定该次对照的试验名。先核对全部机位的镜头绑定、正式相机、原始观测、同列采样与原基线。输入必须是同机位同一套 43 项相机参数，每机位至少两个镜头。

```powershell
.\.venv\Scripts\python.exe -B -m rinkspace ptz-reconstruct $job --stage calibration-trial --output $tag --calibration-baseline geometry_a --trial-id physical_a --workers 6
```

| 组 | 每个实体机位共享的待估参数 |
|---|---|
| `installation` | 11 项。安装滚转、三维支点、摇摄轴两个方向、俯仰轴、三维杆臂与轴间距 |
| `lens` | 17 项。入瞳随焦距变化、主点和变焦斜率、纵横比、Brown 径向和切向畸变及广角项 |
| `joint` | 同时估计以上 28 项 |

- 三组独立起算，固定原机位的滚动快门读出、逐镜 PTZ 样条、场地、站位与原片整数时钟。使用既有物理云台坐标和原生滚动投影，中心差分计算局部导数，固定点保留双轴误差，滑动点使用当前相机的法向。原观测全部保留正权重。同列上沿与广告相对冰线残差按曝光分配额外权重。
- 在同一基线作一次局部线性化，按机位汇总稳健正规方程。每组先记录两倍先验尺度内的拟合提案，再对所有同机位镜头共同施加保护。原来低于 4 像素的滑动点双向约束，固定点按二维欧氏长度约束。全量非线性重投影复验，越线或镜头域不合格则将整个机位的步长减半再验。三组实际比较使用各自保护后的统一参数。
- 从原片重读每镜，并重新求同一原始像素列与冰线、围挡和广告三条投影的交点。与基线沿用相同列、同方向、同材料、同面板、至少三列且连续五次曝光的规则。缺失时保留原持续偏差。按镜头和 PTS 合并同列复测和原实测复核，段数及曝光数须分别不超过各自基线的 90% 向下取整，原合格投影新增越线须为零。重读出现的新阈值事件与逐点几何回退分别记录。
- 数据盘 `qa/ring_audit/<节目>_<运行名>/shared_calibration/<试验名>/` 保存 `models.json` 的机位参数、保护前后逐镜重投影统计，`columns.csv` 的同列对照，`queue.csv` 的逐曝光清单，`shots.csv` 和 `totals.csv` 的验收表。各组原片账本和风险记录位于 `automatic/`。在输入和求解代码未改变时可接续完整镜头。三组均未通过时 `summary.json` 中 `stop` 为真。入口不更改工作版、登记或导出。

## 冻结投影的自动核验与复核对照

`ptz-review` 单独读取已选版本、导出、原片、观测和人员遮挡。输入清单为 [ptz_review.json](../events/ankara_2026/ptz_review.json)。新节目须先完成机位确认和初始重建。下列命令在仓库根目录运行。数据写入数据盘 `events/<event>/qa/ptz_review/<output>/`。重跑相同输入可续接完整镜头。如果修改验收规则，使用新输出名。

```powershell
$job = 'events/ankara_2026/ptz_review.json'
$python = '.\.venv\Scripts\python.exe'
& $python -B -m rinkspace ptz-review $job --output audit02 --stage control --workers 2
foreach ($arm in 'existing','fresh') {
    foreach ($stage in 'evidence','queue','guides','desk','timing') {
        & $python -B -m rinkspace ptz-review $job --output audit02 --arm $arm --stage $stage --workers 4
        if ($LASTEXITCODE) { throw "$arm $stage" }
    }
}
```

### 证据与裁决

- `control` 在历史相机上复演已知阳性、正常对照及导航与旧规则。另按镜头、材料和原生 PTS 比对工作版。旧阳性在现相机上消失时，交给人判断并分开统计。
- `evidence` 逐镜验证相机、场地、遮挡、原片、零留出和正式表演时钟，逐观测重投影，并检查行时刻及帧间中点的模型状态。保留两组偏移网格、靶圈端点和弦、同列冰线与围挡上沿及广告、相邻帧广告纹理匹配。每种读法都可能共享原片误差。最大完整人物框底部的地面反投影对水平和竖直 4 像素扰动的响应只表示局部敏感度。未定位鞋刀或确定接触时刻。
- `queue` 对照原始逐镜报警和冻结清单。七套短节目用扩展清单，已有自由滑用此前同列双参照清单，新节目用原实测与同列双参照的并集。程序先冻结已有节目的规则摘要，校验新节目原片独立性后再用同一代码分流。验证样例只作结果断言。
- `review` 涵盖历史失读与恶化、材料冲突、无观测、持续相反读数、缺少佐证的大偏移及运动分歧。空间大偏移取峰值达到原阈值两倍且持续至少五帧，靶圈取三帧。运动大偏移取两倍，单次也检查。强偏移需要同材料和同类读数在至少三帧提供佐证，运动取一次。补充检查专门保留历史来源和原生时间。
- `veto` 是机器根据实测越线阻止发布。即使只有一种读法触发，也保留证据和拒绝结论。只有 `supported` 字段中的对应信号有复读支持，故障归因仍可能不确定。`unknown` 包括缺测或证据不够的时刻，不予放行。`supported` 裁决仅对原有清晰、无未决记录、有一致几何读数、纹理运动低于阈值且有敏感度测点的曝光成立。任何未决状态都不会触发登记。
- `routes.csv` 逐原始报警列出裁决与同类支持，`evidence.csv` 逐曝光列明来源、疑点和运动状态。分镜文件保留所有复测。源版本的 `automatic` 与 `export` 不改动。`results.json` 内含输入摘要、各节目结果和将所有缺少同类支持的免看片段送回人工时的压力测试。

### 计时与操作

`before.csv` 和 `after.csv` 的每一行对应一次独立打开。任一帧需要人判断时保留整段。新增问题按原生连续曝光追加。原队列按机位及有无同类复读分层，每个非空层抽一段。队列外另按三种机器裁决抽检。抽样使用固定散列排序。全部开销均计入，播放上下文两端各半秒并裁在镜头内。逐段播放时间含重复观看，`unique` 为对两边都去重的原片覆盖时长。两者均不包含人工判断用时。

从本地打开 `existing/desk.html` 或 `fresh/desk.html`。使用支持原片编码和逐帧回调的浏览器，保留数据目录相对位置。按 G 切换显示投影，空格回放，P 跳到关键帧，数字 1 至 4 提交。投影按当前原片的显示时间换算到整数 PTS，屏幕折线经过简化。自动核验只用原始物理投影和测量。

计时从每段开始定位时起，到提交结果为止，含加载、观看、回放和判断，页面隐藏时暂停。首次使用可先做抽样计时对照，在每套节目内按同一散列顺序从两端抽取不同片段，每侧最多八段，交错呈现。按各节目各组样本均值和完整清单长度估算，不能替代全量实测。原始清单和优先复核都完成后报告全量降幅。先后观看同一内容可能带来熟悉效应。反馈单独存放，不自动改判。导出 JSON 后可用下列命令汇总，`--sessions` 接受多个同组记录文件并去重。

```powershell
& $python -B -m rinkspace ptz-review $job --output audit02 --arm existing --stage timing --sessions "$HOME\Downloads\ptz-existing-timing.json"
```

两轮实测不全时 `measured_reduction` 留空。该验证针对异常复核，保留正式验收的整镜连续目视要求。

### 复测原先免看、缺少同类佐证的片段

先保留上一轮的规则、曝光表、报警来源、原始队列、人工队列与画面投影。以下命令以 `audit02` 为只读输入，写入独立目录 `audit03`。复用上文的 `$job` 与 `$python`。

```powershell
& $python -B -m rinkspace ptz-review $job --output audit03 --stage control --workers 2
if ($LASTEXITCODE) { throw "control" }
foreach ($arm in 'existing','fresh') {
    foreach ($stage in 'reread','adjudicate','desk','timing') {
        & $python -B -m rinkspace ptz-review $job --parent audit02 --output audit03 --arm $arm --stage $stage --workers 4
        if ($LASTEXITCODE) { throw "$arm $stage" }
    }
}
```

1. `reread` 从原队列中提取未进入人工队列、全段被机器拦截且没有同类复测支持的任务。按照节目、镜头、材料、原生 PTS 重新解码。读图时不使用原偏移和符号引导搜索。靶圈用对弧配准、对角对称与暗部积分。广告按笔画分组，测量拖影，跳变沿用原先连续历史的两个端点。冰线换列，围挡与短边重新采样，运动剔除原跟踪点附近区域，做原分辨率双向匹配。原片、投影和遮挡掩膜仍为共同输入。分镜目录的 `alarms.csv` 与 `readings.csv` 以从零开始的 `seq` 关联，`native.csv` 与 `tracks.csv` 保留读数及跟踪。
2. `adjudicate` 复演全部镜头的首次分流，逐项核对两份原队列。对每项报警，要求同一读法、同材料、同方向，满足原像素阈值和连续长度。原阈值由 `ptz_review_reread.limits` 提取。分组读数同时越线，组间差值至多为阈值与 2 像素中的较小值。对弧配准可单独佐证圆心平移，不能佐证直径。漂移只比较原峰值分区。反向跳变要求原分区同轴的相邻反向脉冲。缺测不能填零，强冲突交回复核。
3. 撤销报警要求所有报警时刻均有完整反证，幅度不超过 2 像素且不超过原阈值一半。广告跳变额外要求原画首尾双向配准通过，详见 `photographic.csv`。禁止用单次失读或缺少反向脉冲撤销报警。保护样例和其他独立异常不得据此解除。撤销原报警后保留该曝光的其他疑点，状态回到未确定。
4. `verdicts.csv` 逐项记录结果、有效读数、连续支持起止点、冲突与缺测情况。`cases.csv` 按原任务裁决。每项都解决且至少一项复现才自动拒绝，全部被反证才算误报。其余原段完整记入 `returned.csv` 和 `after.csv`，包含部分确认的片段。原决策和抽样开销全部保留。`evidence.csv` 给出最终逐曝光去向，`previous` 对应上轮。原始投影与全部原读数仍在父目录。
5. 在 `desk.html` 选“只看复测退回”即可筛选新增判断，按 P 跳到未决报警峰值。该选项和“优先复核”共用同一份结果与计时。切换到完整清单时已做过的任务自动跳过。两轮完整计时仍须使用各自对应的任务索引。

### 用前后清晰帧和当前帧的边缘复查靶圈

以 `audit03` 的完整队列为输入，另存 `audit04`。保留前两轮的签名、原片、遮挡掩膜、场地、相机轨迹和投影文件。已有组先运行并冻结规则，新节目使用同一规则。

```powershell
& $python -B -m rinkspace ptz-review $job --output audit04 --stage control --workers 2
if ($LASTEXITCODE) { throw "control" }
foreach ($arm in 'existing','fresh') {
    foreach ($stage in 'ring-frames','ring-track','ring-queue','desk','timing') {
        & $python -B -m rinkspace ptz-review $job --parent audit03 --output audit04 --arm $arm --stage $stage --workers 8
        if ($LASTEXITCODE) { throw "$arm $stage" }
    }
}
```

1. `ring-frames` 只选待判材料全部为靶圈的原复核段和复测退回段。按原始报警区间提取未决项，核对材料和曝光覆盖。在同一镜头、同一靶圈前后各 8 个曝光内读取原片亮度，遮去人物和字幕。分镜目录的 `index.csv` 和 `native.npz` 保存原生 PTS、裁剪位置、亮度及冻结投影。
2. `ring-track` 在目标帧上分开估计圆心和直径，用另一组交错的可见边缘校验。前后各取清晰邻帧，依清晰程度和距离选取。补偿冻结投影的变化后，左右弧段分别做正反向梯度配准。每侧相关系数至少 0.68，与次峰相差至少 0.012，往返误差至多 2 像素。缺少对应点时才用较宽滤波重试。原报警的大小和方向不参与读图或选帧。分镜目录的 `tracking/edges.csv`、`links.csv`、`targets.csv` 可查边缘、匹配尝试和最终读数。
3. `ring-queue` 要求目标帧两组读数和前后传入值均与报警同向并达到原阈值。中心偏移至少 8 像素，直径差至少 12 像素，四个读数的极差分别至多 5 和 10 像素，纵向传入误差至多 2 像素。要求同材料连续 3 个曝光，原端点报警按原规则核实 1 个曝光。端点、平移和直径报警还要看清两端。每个未决项都复现且无反向冲突、无保护条件时才整段自动拒绝。其他情况保留完整人工任务。该阶段不自动放行。
4. 每组的 `ring_cases.csv`、`ring_alarms.csv`、`targets.csv` 分别给出片段、报警区间和逐材料逐曝光读数。`removed.csv` 保存转为拒绝的原任务，`after.csv` 保留其余任务，`evidence.csv` 中 `prior_verdict` 与 `verdict` 可逐曝光比较。已有组的 `history.csv` 分列原检测和新跟踪结果。用 `desk.html` 的“只看靶圈待判”或地址片段 `#rings` 筛选，按 P 定位。它与“优先复核”共用判断和计时。原速播放时长按各任务含上下文的帧数累计，人工计时仍需导出复核记录。

### 核实未持续越线的靶圈报警

使用 `audit04` 及其已签名的上游结果，在单独目录中复演。该阶段不会写回相机、场地或原始报警。

```powershell
& $python -B -m rinkspace ptz-review $job --output audit05 --stage control --workers 6
if ($LASTEXITCODE) { throw "control" }
foreach ($arm in 'existing','fresh') {
    foreach ($stage in 'ring-counter','desk','timing') {
        & $python -B -m rinkspace ptz-review $job --parent audit04 --output audit05 --arm $arm --stage $stage
        if ($LASTEXITCODE) { throw "$arm $stage" }
    }
}
```

1. 只处理上一轮 `ring_question` 恰为 `threshold` 的人工任务。按原 PTS 重新解码并校验未屏蔽像素。每项原报警的每个曝光都要有同材料的目标边缘、交错复测、前后双向传入位置和原弦长读数，水平偏移绝对值均不超过 2 像素。检查直径、读数质量和先前相互冲突的测量。单侧反射匹配缺少另一半时不计作圆心读数，单侧本身越线也阻止撤销。
2. 在原生像素列上定位相反极性的上下边缘，拟合半弦长平方随横坐标的二次曲线。允许高度和直径自由变化。整组、交错分块以及逐一去除每个分块后的圆心都要在 ±2 像素内。分别约束圆心向左右偏移至少 8 像素并重新估计其余系数。整组误差和两次在另一组列上的预测误差都要达到自由模型的两倍以上，按半弦长平方的均方误差计算。
3. 目前能自动归因的是内圈中央像素对亮度拟合的干扰。用原方法复现越线，要求与原读数相差至多 1 像素。只改变中央取样范围，沿用环带读法，偏移须回到 4 像素内、直径差小于 12 像素。外圈、端点报警及无法复现原因的样本保留人工。任一曝光缺证、其他报警或弱读数未解决、保护样例、运动异常或冲突都会保留整段。
4. 每组的 `counter_cases.csv` 记录片段裁决，`counter_alarms.csv` 对应原报警，`readings.csv` 记录原始和复测读数、分块误差比及阻止撤销的原因。已有组 `controls.csv` 记录历史样本通过反证前置条件的情况。只有 `withdrawn.csv` 中的原任务移出人工队列，`evidence.csv` 对应状态由 `review` 变为 `unknown`。在复核页选择“只看反证不足”或使用 `#counter`，与优先复核共用本轮进度和计时。

### 按播放成本核查长段和多材料异常

从靶圈反证后的队列出发，单独生成复核结果。两组共用规则，先完成既有节目组，再跑新节目组。

```powershell
& $python -B -m rinkspace ptz-review $job --output audit07 --stage control --workers 7
if ($LASTEXITCODE) { throw "control" }
foreach ($arm in 'existing','fresh') {
    foreach ($stage in 'material-frames','material-support','material-queue','desk','timing') {
        & $python -B -m rinkspace ptz-review $job --parent audit05 --output audit07 --arm $arm --stage $stage --workers 7
        if ($LASTEXITCODE) { throw "$arm $stage" }
    }
}
```

- 每组的 `ranking.csv` 以各任务含上下文的原生帧数和时基计算原速播放时长，长段优先，同长时按待判材料数降序。仅选择含几何疑点的直接待判和复测退回任务，要求时长至少 2 秒或含多个信号或多种待判材料。保留独立抽查。人工耗时由复核页导出计时记录后另算。
- `material-frames` 按原任务、原报警、材料和整数 PTS 重读疑点，已做过的复测和跟踪沿用原结果。广告、冰线、围挡和运动使用各自的原阈值和连续性要求。靶圈轮廓允许对弧读数独立确认，目标帧双份直接读数如有不符则不能采用该结论。端点、平移和直径要求双端跟踪。冲突优先保留。
- `material-support` 补查原任务中已拦截、但缺少同类复测支持的区间。每个补查项单独裁决。即使同一时刻已有其他确认项，缺证和冲突仍整段送回人工。分镜目录 `measurements` 与 `support` 中的 `alarms.csv`、`readings.csv` 和 `rings/tracking/targets.csv` 可核对读数。旧读数可沿 `results.json` 的上游标识查回。
- `material-queue` 在冻结场地、逐镜头相机和原片上重放整组决策。所有待判项和补查项都已确认、原任务全部核心曝光均被拦截，才移出人工。没有自动放行。其余任务保留从首个到末个未决曝光的一段连续画面，前后各附半秒并受原窗口限制。保留身份、历史、运动冲突等疑点和已知样例。每个原任务至多对应一个新任务。
- `costs.csv` 和 `materials.csv` 分列任务与报警。后者的 `from_pts` 和 `to_pts` 是实际连续复现的首末点，不能将整个报警期都当作重新测出的越线点。`evidence.csv` 的 `required` 标记必须人工查看的曝光。`withdrawn.csv` 是整段确认异常的任务，`whole.csv` 仅去掉这些任务，`after.csv` 进一步限定播放范围并按剩余时长排序。各表的末点 PTS 均包含该次曝光。
- `desk.html` 中的“只看长段和多材料”或 `#costly` 与优先复核共享判断、进度和计时。按 P 查看关键帧，完整播放后按 N 按时间顺序轮看缺证或冲突的报警峰值。投影显示沿用原始辅助线，播放、判断和计时均不写回模型。

### 复测退回任务的整段裁决与分项计时

从已按成本排序的队列读取所有 `returned` 任务，包括时长超过两秒的退回段。沿签名查回原始报警、同类读数、靶圈跟踪和保护状态。保留原首末曝光、上下文及顺序，只有确认了全部未决报警且没有保护条件或冲突时才整段自动拦截。不会撤销报警、自动放行或修改投影。

```powershell
& $python -B -m rinkspace ptz-review $job --output audit08 --stage control --workers 6
if ($LASTEXITCODE) { throw "control" }
foreach ($arm in 'existing','fresh') {
    foreach ($stage in 'return-frames','return-queue','desk','timing') {
        & $python -B -m rinkspace ptz-review $job --parent audit07 --output audit08 --arm $arm --stage $stage --workers 6
        if ($LASTEXITCODE) { throw "$arm $stage" }
    }
}
```

- `return-frames` 在原生亮度和颜色平面重测。避开原跟踪点，用双向光流检查运动，并保留原区域、轴和漂移区间。交错列核对冰面双边缘和围挡，独立网格核对广告笔画与拖影。广告变化量沿用原起止点。短于持续要求的围挡和靶圈轮廓报警会补读同镜头相邻曝光。原报警必须被连续证据覆盖，禁止借用旁边一段异常。读数、原生列和轨迹保存在分组目录 `measurements/<programme>/<shot>/`。
- `return-queue` 重放冻结输入。保持材料、阈值、方向、连续性和原始任务边界。靶圈中心须由目标曝光两组直接边缘读数及两组环带或弦长读数共同确认，端点和直径沿用双端跟踪约束。缺证、临界、冲突、历史保护和只确认部分报警的段仍保留人工。每组 `return_cases.csv` 记录整段裁决，`return_alarms.csv` 记录各项的原始结论、复现区间与方法，`rim.csv` 提供靶圈读数。`withdrawn.csv` 中的段转为异常拦截，`evidence.csv` 保留变更前后的判定。
- 复核页可选择“只看复测退回”或 `#returned`，按 P 定位关键帧、N 定位后续未决项。完整播放后按数字键判断，页面显示上一段前台耗时。前台记录从开始或上一段提交时起，分开记录切换、片头定位、首播、按键定位、回放定位、回放、末帧校正和判断。判断耗时是完整看完后至提交期间的前台停留，扣除定位和回放。在播放中同步思考的时间归入播放，页面失焦、隐藏或停止计时后不累计。旧记录只有总耗时时不会填造分项。
- 在页面导出计时记录。下面的 `$logFile` 指本机导出的 JSON 文件路径，`$arm` 要与记录所属组一致。部分完成也可统计已完成任务。仅同组前后两份完整真人记录可报告实测总耗时降幅。多次导出同一记录按任务去重。

```powershell
& $python -B -m rinkspace ptz-review $job --parent audit07 --output audit08 --arm $arm --stage timing --sessions $logFile
```

分组目录 `timing_events.csv` 按动作保留原片 PTS 和毫秒，`responses.csv` 按片段汇总，`timing.json` 另列退回任务的统计。未提供真人记录时仅生成 `timing_empty.json`，保留未知值。无界面播放器测试的技术耗时单列，不进入真人记录。

### 跨节目双批抽样计时

数据盘 `audit08/first24/` 下的 `plan.json` 固定两批原始任务 ID、队列签名和关键帧位置提示，`names.json` 提供节目显示名。首批页面和已完成的日志保留原版。复现时先生成 A，收回 A 的导出后再生成 B。

```powershell
$dataRoot = (Get-Content -LiteralPath configs/storage.json -Raw -Encoding UTF8 | ConvertFrom-Json).data_root
$work = Join-Path $dataRoot 'events/ankara_2026/qa/ptz_review/audit08/first24'
& $python -B -m rinkspace ptz-review $job --output audit08 --sample first24 --stage desk
& $python -B -m rinkspace ptz-review $job --output audit08 --sample first24 --stage timing --sessions "$HOME\Downloads\rinkspace-review-A.json"
if ($LASTEXITCODE -ne 0) { throw '首批计时校验未通过' }
if (-not (Test-Path -LiteralPath "$work\session-A.json")) {
    Copy-Item -LiteralPath "$HOME\Downloads\rinkspace-review-A.json" -Destination "$work\session-A.json"
}
& $python -B -m rinkspace ptz-review $job --output audit08 --sample first24 --post --stage desk
& $python -B -m rinkspace ptz-review $job --output audit08 --sample first24 --post --stage timing --sessions "$HOME\Downloads\rinkspace-review-B.json"
```

- 从退回队列中选取只有一种报警类型且没有已确认项的片段。两批各 12 段靶圈轮廓、8 段广告、4 段参照，共 9 套节目，每套 2 至 4 段。参照各取短边、围挡下沿、背景反向跳变、冰线与围挡上沿一段。这是有意提高靶圈和广告占比的样本，不能直接按均值推算全队列。
- 在同一节目、同一报警类型内配对，优先同机位、同退回原因、相近曝光数和疑点数。播放区间连同上下文在两批内外均不重叠。按 8 段一组交错安排临界和缺读数案例，保留配对顺序。两批各 1,270 帧，主机、副机、端部各 18、2、4 段。23 对退回状态相同，21 对机位相同。`batch.csv` 和 `reserved.csv` 分列两批的来源和原片时间。上面的 `$work` 为数据盘的 `audit08/first24` 目录。
- 方向提示取冻结投影在关键帧中进入画面的轮廓位置，不能用作测量。广告字尾依照赛事字组定义区分。原片按原速播放，P 定位关键帧，G 切换投影，N 切换多个疑点。1 表示贴合，2 表示错位或跳动，3 表示系统认错对象或边缘，4 表示无法判断。结果单独保存，不改正式队列。
- 首批空格回看。第二批打开 `B/desk.html`，空格或单击画面暂停和继续，← 和 → 按原片整数 PTS 移动一帧，R 从头回放。首播结束停在疑点，每 8 段自动停表。靶圈和广告并排显示同帧原画和投影局部，隐藏四层靶圈正中的小圈投影。其余轮廓沿用冻结参数。
- `B/paired.csv` 和 `B/paired.json` 只比较 A、B 都有真人记录的配对，另列两侧都未中断的子集。逐帧定位、自动定位计入总耗时，首播期间暂停观察和播完后的判断合计为判断时间。报告同时保留回答分布和回放时间。
- 完成后点击「导出计时记录」。暂停后也能导出已完成部分。支持一次读入多份同批日志，去掉完全相同的答案，拒绝冲突记录。以真人在前台的判断和回放时长为重点，同时报告总时长、主动回放、定位、切换、投影开关、恢复次数和无法判断率。回放、跳转和失焦时段均从判断时间中扣除。样本量与全队列统计分开，首批不计算前后降幅。

## 用固定印刷图案修复连续 PTZ

`ptz-repair-print` 在独立目录对已冻结的整批自动结果求解。输入沿用原片整数 PTS、原生时基、原始读点、场地和固定物理机位，仅调整连续的摇摄、俯仰和对数焦距。对同一块板、同一个单词、同一可见字段，分别计算绝对偏差和最长 0.2 秒的连续差分。缺帧、裁切字段变化、切镜均断开历史。已有四层靶圈中心只参与历史投影保护。

下例在仓库根目录运行。将作业和父目录替换成当前已完成复测的批次，两个候选名使用新的数据目录。只有最后一步使用人工记录，没有人工样本时省略 `--sample`。

```powershell
$job = "events/ankara_2026/ptz_review.json"
$parent = "audit08"
$python = ".\.venv\Scripts\python.exe"
$env:PYTHONPATH = "src;."
foreach ($profile in @("conservative", "regional")) {
    foreach ($stage in @("solve", "validate")) {
        & $python -B -m rinkspace ptz-repair-print $job --parent $parent --output "ink_$profile" --profile $profile --stage $stage
        if ($LASTEXITCODE -ne 0) { throw "Failed $profile $stage" }
    }
}
foreach ($stage in @("compare", "screen", "report")) {
    & $python -B -m rinkspace ptz-repair-print $job --parent $parent --output ink_regional --alternative ink_conservative --stage $stage --sample first24
    if ($LASTEXITCODE -ne 0) { throw "Failed $stage" }
}
```

- `conservative` 限制原固定点在两轴上的位移余量。`regional` 约束固定点的二维误差，并保护各区域笔画中值和时间差。求解后用原三维位置复投，任何原合格点新增 4 像素越线都回退。原片复测还检查冰线、围挡、靶圈、运动和其他印刷内容。
- `compare` 对相同原片重新读字，按整段双重通过数、恢复的报警读数依次选候选。`screen` 在加密位置复验。此步出现新增越线会在 `report` 整镜回退。只有同一待办内的全部信号、全部曝光证据完整，且没有保护项或未决材料，才计入可减少的人工段数。
- `selection.json` 列出实验选用的相机路径和哈希，`projection_cost.csv` 保留各镜原合格点的平方误差和变化，`summary.json` 另算要求整镜原合格点均方根误差不升时仍可移出的段数。`human.csv` 对照原人工记录，`alarms.csv` 与 `readings.csv` 可追到各段和各曝光，`visits.csv` 与 `remaining.csv` 对照原始待办。命令不会登记相机或覆盖原复核队列。

## 在已导出的相机上修复局部跟踪中断

输入为同一节目已完成的自动重建，保留原始观测、轨迹、像素台账和导出。将 `$job` 设为节目 `ptz_reconstruct.json`，`$tag` 设为原重建的输出名。每次新实验换用独立的 `$trial`，同一批的四步使用同一名称。

```powershell
$python = ".\.venv\Scripts\python.exe"
$trial = "motion01"
foreach ($stage in @("motion-tracks", "recover-motion", "motion-verify", "motion-video")) {
    & $python -B -m rinkspace ptz-reconstruct $job --output $tag --trial-id $trial --workers 5 --stage $stage
    if ($LASTEXITCODE -ne 0) { throw "ptz-reconstruct $stage failed" }
}
```

- `motion-tracks` 逐镜核对原片、轨迹、观测及整数 PTS。在几何不足、运动异常和变焦突变的邻域，从原片重新采集相邻曝光的双向背景对应点。遮罩覆盖选手、计分牌和边缘，原跟踪记录另存。
- `recover-motion` 在原轨迹上细分时间控制点，仅调整局部摇移、俯仰和变焦，固定场地及物理安装。用全部原观测的原材料和原位置复投，分别保护原合格子集与全体的平方误差和。原合格点越过 4 像素、运动支持丢失或帧间投影异常时放弃候选。
- `motion-verify` 用不依赖候选相机的跨两帧模板搜索复测，缺少对应点时保留原轨迹。核对冰线与上沿、广告及其他可见材料，组合后按整镜复算。输出包按原时基保存，未修镜头沿用原解。相邻帧误差仅统计有至少 12 对有效新对应点的间隔，绝对位置对齐另看材料读数。
- `motion-video` 输出全片叠图，逐帧核查时基和 PTS，四层靶圈隐藏最中心小圈。可复用相机、原片、绘制代码及成片哈希一致的分镜视频。

产物写到原重建数据目录的 `motion_recovery/<trial>/`。相机在 `export/camera.npz`，全片在 `review/projection.mp4`，逐镜统计在 `shots.csv`，选用和回退原因见 `evidence/<shot>/verified.json`。该流程保留原导出，不登记新参数。
