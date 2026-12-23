# 局部修复、候选生成与实扫

从工作树根目录运行。需要项目依赖与 `refinement` 可选依赖，开发环境额外安装 `dev`。未安装源码包的 lean 工作树在当前 PowerShell 中设置 `$env:PYTHONPATH="$PWD\src;$PWD"`。下文的 `$out` 指独立、预先存在的任务输出目录，`$in` 指输入清单所在目录。不要把 `$out` 指向原始资产目录。

## 历史导入与重放命令

```powershell
python -B -m rinkspace local-refine inspect --binding "$in/binding.json" --read-only
python -B -m rinkspace local-refine inspect --binding "$in/binding.json" --read-only --out $out
python -B -m rinkspace local-refine scan --run "$out/run.json" --policy "$in/policy.json" --observations "$in/catalog.json"
python -B -m rinkspace local-refine plan --run "$out/run.json" --review-input "$in/cases.json"
python -B -m rinkspace local-refine compare --run "$out/run.json" --decisions "$in/decisions.json"
python -B -m rinkspace local-refine splice --run "$out/run.json" --selection "$in/selection.json"
python -B -m rinkspace local-refine verify --run "$out/run.json" --scope local
python -B -m rinkspace local-refine verify --run "$out/run.json" --scope full
python -B -m rinkspace local-refine validate --records "$in/records.jsonl" --roots "$in/roots.json"
```

省略 `--out` 的 inspect 只写标准输出。指定目录时，只有清单、按摘要命名的阶段产物和同目录临时文件会写入任务目录。每阶段最后原子发布 run.json。传 `--resume` 只读取已发布且签名、实现、依赖版本和所有登记文件摘要一致的阶段。修改输入、配置或实现后使用新的输出目录。失败不会替换上次可用清单。磁盘预检沿用 experiment_runner 的空间告警、阻断和增长门禁，描述文件的 storage 可传 task_quota_bytes、planned_peak_bytes。

退出码 0 表示该步骤通过，1 表示待审或材料不全，2 表示硬拒，3 表示缺依赖或必需文件，4 表示资源或 I/O 阻断。待审状态保留可追溯的历史结果。只有已绑定、已选且门禁允许的增量才能重放。所有命令均不登记节目。

## 输入与界面

- **绑定**可直接传运动登记，也可传含 registration、repo、data 的 JSON。原生包另传 bundle。只有冻结相机登记时需额外提供 packet 和 packet_sha256。optional 是非必需旧目录或文件列表。相机、配方冲突和掉帧来源分歧单列，父包摘要不符会拒绝。分层状态从曝光层的 tick、频率和机位延迟计算。原生包保留 PTS、时基、配方点与观测掩码，禁止二次补时。
- **观测**用 catalog 将 feet、intervals、detail、foreground 映射到 CSV。值为相对目录文件名或含 path、sha256 的对象。feet 按 frame、shot、foot 定位独立曝光，用 pts、state、可选 motion_ns 交叉验证。叠化有歧义时必须提供 shot。重复呈现保留在 Clock。可选列含 direct_px、weak_px、contact、z、other_z、load、confidence、union_gap_px、same_foot_px 和 unsupported_outline_px。foreground 用 frame、shot、pts、p90_distance_px 及可选 patch_area_px。已有前景和模型布尔掩码可调用 scan.coverage 计算双向距离及鞋体并集。intervals 与 detail 按主曝光脚、下一帧 next_frame 或 following 关联。历史原表按摘要保留，记录中的来源序号从表头后首行起算，空值和未知接触保留。
- **策略**由调用方提供 contact_mm、direct_gt_px、leak_p90_px、unsupported_outline_px、across_mm、both_mm、air_phases、scan_steps、fine_steps、near_mm、union、floor_mm、soft_mm、min_gain、curve_value_tol、curve_rate_tol。union 是组成告警并集的信号名数组。导入 near1_mm、1mm_across_mm 时应选择匹配的近冰测量口径。线上策略须在比较前锁定。
- **分窗**可先传空对象。cases 追加人工项，每项含 id、queue、first、last、anchor、pts、side、kind、reasons、reason。可选 state_ranges 收窄姿态许可，interval_ranges 收窄纯区间许可，frozen 指定固定链，区间采用左端索引，所有范围均含首尾。纯帧间窗采用 interval_side 和 interval_only，K 为空。受保护或跨断点的未决窗只能复核。views 使用 pts、pairs、direction、selection_score 排序。action_guards 与 trial_ledgers 使用规范的同名子结构，后者不允许以未知资格填零。
- **历史比较**的 candidates 行含 id、window、hard_hits、shoe_min_mm、soft_max_mm、protected_regressions、paired_gain、uncertainty。选中行还需 select 和增量 sha256。鞋壳、同侧、接缝、冻结区反例以及动作退化优先淘汰。exposure_tie 缺独立反证时保留父版。physical_counterexample_ids 还需 physical_checks 同时确认 independent、both_feet、seams、pose。历史缺完整账本时 compare 保持待审。候选图像预测只用于排序。
- **拼回**输入 parent_sha256 与 controls。每份增量含 id、window、mode、path、sha256。自由腿与接触模式使用 NPZ 数组 k、b、quat，依次为状态、左右侧索引和髋膝踝四元数。接触模式还需 height、score、support、settings，指定网格步长 grid_step_ns、过渡时间 blend_duration_s、tail_gain 和 reach_margin_m。已存滚动控制通过 rolling 提供。纯区间增量给出 ns 或 pts、cols、delta、rate，保留父曲线节点，端值与端导数相等。独立增量相交时拒绝。默认只记录重建清单与数组内容摘要，`--write-packet` 显式输出独立 NPZ。Patch 的候选资产摘要对应实际输出文件。
- **核验**按 K、I、H 审核字段与关节，细分到共同 Hermite 网格，逐通道核查值与一阶导数。local 覆盖影响区和两端外侧一段，full 覆盖全部运动间隔。每段按真实时长向上取整至最大步长 0.1 ms。可传 `--evidence` 指向同 run、同父候选、同观测和同 Clock 摘要的 QA 信封。缺实扫时只输出计划，返回待审。完整验收仍需物理见证和人工判断。
- **规范校验**使用随包的 local_refinement_spec.json。validate 读取按依赖拓扑排序、同 run_id 的标准信封 JSONL，roots 可映射 repo、data、task 到实际根以核查资产摘要。阶段侧表 Inventory、Alerts、Assessment 等用于历史适配，完整跨表校验需要同属一个运行的 Binding、Clock 及各类被引用记录。历史脚本不作为可执行输入。

## 历史回归

`python -B scripts/verify_local_refinement.py --repo <登记仓根> --data <只读数据根> --out <任务输出根>` 读取历史夹具。按归档数值环境复现使用 NumPy 1.26.4、SciPy 1.13.1，禁用 GPU，线性代数库单线程。历史曲线的滚动部分从已核摘要的归档候选切片导入。精确等值比较包含这些控制量。各样本路径、预期值和历史策略仅在回归脚本及测试内。


## 生成、比较与实扫

使用已完成 inspect、scan 和 plan 的独立输出目录。生成链目前采用分层曝光包、明确的相机与 FK 评分表。原生 PTS 包继续通过 inspect 核对输入，原有 body-refine 入口保持独立。窗口选择、原始读点、人工估读与变体配置一起写入 requests.json。生成链从 run.json 读取竞争结果和增量，禁止再传外部 decisions、selection 或 QA 代替本轮实扫。

```powershell
$run = Join-Path $out "run.json"
python -B -m rinkspace local-refine propose --run $run --requests "$in/requests.json" --workers 2
python -B -m rinkspace local-refine compare --run $run
python -B -m rinkspace local-refine splice --run $run --write-packet
python -B -m rinkspace local-refine verify --run $run --scope local --execute
python -B -m rinkspace local-refine verify --run $run --scope full --execute
python -B -m rinkspace local-refine review --run $run --view crops-curves
```

建议先检查每一步的退出码、summary 和 manifest.warnings。待审可继续取证，硬拒停止采纳。verify 省略 `--execute` 只建计划，计划使用独立的阶段键。review 优先使用已执行的全片 QA，也可以在只跑过局部时制作标明局部范围的证据页。父解全部保留时没有新运动包可拼回。签名一致时在单条命令追加 `--resume`，对改过的 inputs 或实现开新目录。

### 输入和权限

- 请求根包含 score、assets、source、seed、settings 和 jobs。score 和 assets 内每项带 path 和 sha256。score 提供 frame、pts、motion_ns、joint、rotation、steel_lowest。source 为原片路径，审阅前与父包的 source_sha256 核对。跨窗组合在 joint 列表中声明，每组列出 window 的有序 ID。crosscheck_serial 开启后会把多线程结果与单线程逐变体复算的增量摘要及失败原因比较。
- 每个 job 指向 plan 的 window，声明 mode、side、objective、连续 ids、frames、anchor、obs、raw、variants 和按需使用的 solver、contact。ids 是状态行，frames 是实拍帧号。obs 的 L / R 记录按对应相机行 rows 给出像素 target、sigma、allow_axis。每个姿态的读点依次为膝、踝、鞋面和两个钢刃端点，缺测用 null。raw 是配对评分用的直接段，含 i、frame、pts、side 索引与 target。原始观测与估读分别提供，不能把预测当成独立证据。contact 用 state、side、hint 表示已核对接触。
- variants 中每项包含 name、profile，可用 after 列出前置「窗名.变体名」。候选读取不可变父包。依赖图分层并发，前置失败阻断依赖项。相交的实际影响区间不能按独立增量联合写入。每窗保留父解，Recipe、Increment、CandidateEvidence、Trials 与 Manifest.trial_ledgers 关联解算参数、失败见证、评分及选择。拟合失败的变体没有伪造增量。
- 策略文件继续定义检测和曲线误差限，额外给出 workers、screen_steps、support_mm、floor_mm、soft_mm、min_gain、uncertainty、bridge_limit_deg、sweep_batch、surface_batch、device、crop_border。姿态以四元数保存，几何以 m 存储，拟合长度和物理结果使用 mm，投影及不确定度使用 px。时间从整数时基转换，求解角增量与轨道参数按名称采用度或弧度。
- K 是状态与关节的交集。拼回时重新核对允许链、冻结链、保护状态、真实影响 I 和导数承接 H。使用居中差分导数的上肢、手指和骨盆会影响姿态邻段之外的前后各一段。不能复用下肢的单段范围。窗口越界直接拒收。

### 五类策略

| 策略 | 输入及受限操作 | 判定 |
| --- | --- | --- |
| association_only | detections、baseline、各方案 assignments 与 min_axis_px。每次关联保留原始边、材料、撤销原因和图像来源 | 每条 physical_edge_id 在同一解释里只能使用一次。短段降为中心点。只有独立 identity_checks 支持同分母竞争，缺证保留父版 |
| free_leg | 单侧髋膝踝 9 个局部旋转变量。seed_indices 指定 PCHIP 初值节点，seed 定义包络扰动，支持纵深与膝向分支 | 三色有限差分、带状阻尼法方程。未观测材料轴的权重保持缺失，对侧与上身冻结 |
| contact_transfer | 双侧高度、低掠、分膝、点齿及踝部轨迹。可用 separate 预分鞋，rolling 指定支撑侧、帧范围和拟合控制 | 拼回后用 rolling_support 自主生成滚动控制。未含 IK 的曲线可请求 between_exposure_clearance。触发位移限制、碰撞或表面门禁均留见证 |
| interval_only | 允许区间含两侧缓变过渡。profile 声明 step_ns、transition_ns、max_offset_m，或 rolling 与 subdivisions | 冻结曝光两端和外侧切线，单调高度目标或材料滚动修正。曝光等价时需独立物理反证，同时核对双脚、接缝及曝光 |
| upper_chain / coupled | roll_degrees 运输滚转。wrist_m 和 orbit_degrees 需要明确 unlock_reason，手指限抓刀冲突，骨盆限不可达且需显式解锁和反例 | 窗口必须授权对应链。arm_observations 绑定带来源的关节读点，hand_guard 需提供来源及两侧 palm_mm、fingers_mm 预算。掌指网格在曝光及中点复测。缺少证据不会自动改姿态 |

多窗比较枚举含全父解与单窗替换的笛卡尔积，要求公共父包与观测摘要一致，目标可比、影响区互斥。CombinationGrid 记录连接段姿态角步长和冻结关节，完整刚体与软表面实扫在联合入选、拼回之后执行。比较阶段的低密度筛查用于淘汰，验收仍用真实时间步长。对同一动作出现冲突或保护反例时默认保留父版。

### 环境、资源和审阅

实扫需项目人体运行环境的 PyTorch、PyTorch3D、SMPL-X 模型和 CPU 表面相交库。将 RINKSPACE_INPUT_ROOT 指向只读数据根，RINKSPACE_BODY_SURFACE_LIBRARY 指向本机表面库。使用 CPU 时把策略 device 设为 cpu，CUDA_VISIBLE_DEVICES 设为 -1，OMP_NUM_THREADS、MKL_NUM_THREADS、OPENBLAS_NUM_THREADS 设为 1。程序使用分块 FK、筛查和按窗复用的投影。求解并行度由 workers 限制，表面核串行执行。预留包括两份表面网格、候选增量和最终运动包的预算。沿用 150 GiB 提醒、80 GiB 高缓存阻断，任务输出严格小于 5 GiB，可设置更小配额。

实扫对每个连续区间取 ceil(Δt / 100000 ns) 步，同一连通段共享端点只计算一次。programme_clearance 检测跨块骨段、同侧鞋壳、双鞋、硬件和冰面。每个曝光及相邻中点调用 exposure_surface_check 和分层见证。surface_hot_cache 按参数、设备、采样时刻分键，临时目录限定两个槽，关闭映射后释放。软表面见证包含部位、峰值位置及深度，抓刀仍需单独核对实际掌指与鞋刀接触。

审阅经 frame_cache 流式按原片整数 PTS 取图。Compare 页面和 ReviewIndex 共用原片裁切、透明投影与 XYZ 曲线。整套目录需保留在一起。原片裁切范围覆盖有效读点和所有可重建对手，失败前没有增量时只给文字原因。页面提供父版、工作候选、关键弃解、遮挡及保护提示。人工记录缺失时 Review 保持 pending。

### 独立支撑链、组合反例与掌指回读

`contact_transfer` 读取任务的 `side`，单侧求解只产生该腿增量，滚动段也限于授权侧。定义小窗时把整个改变区及边界上的已知接触记录放入 `contact`，包括旧异常编号以外的状态。未知读点保持未知。可用 `review_frames` 追加原片定位帧。

`compare --vetoes <文件>` 可引用反证，文件需包含 `parent_sha256`、`trials_sha256`、`assets` 及 `reject`。每条否决列出 `candidate_id`、`reason`、`evidence_ids`。可选的 `notes` 以窗号索引。只有原本通过筛选的挑战者才能参与后续竞争。父解始终保留。

对时间重叠、两条腿分别求解且均有直接刀段的窗口，在同一文件的 `screen_pairs` 中给出窗号二元组。逐对比较父解、单侧替换和双侧组合，每侧只计本侧读点。组合在共同影响段及相邻段重新检测刚体和软表面，结果见 `CombinationGrid` 与 `JointScreen`。拼回禁止同区间同侧重复写入。验收根据实际拼包逐侧重投，新增接触冲突拒绝，继承的旧冲突保持待核。

在请求中附带 `grasp` 可启用全片掌指检查。`actions` 和 `field` 为绝对路径与 SHA-256 组成的资产引用，`sub` 为每区间正整数步数，`reference` 可指向同网格父版 CSV。所有引用也加入 `assets`。执行 `verify --scope full --execute` 后，`GripDistances` 逐手覆盖全部进入、保持及退出区间，`GripWitness` 按相位汇总五指、手掌、钢刃和鞋壳距离，并记录骨段命中和掌指网格变化。缺样、重复样点、时钟或手脚身份不一致会阻断对照。人工审阅仍需独立记录。

### 从待审父包续算

登记保持原样。给 inspect 的绑定描述符增加 `lineage`，其中 `base` 和 `base_sha256` 指向登记入口，`run` 用 `path`、`sha256` 和 `implementation` 固定前一轮清单及其实现摘要。`packet` 和 `fk` 分别引用带摘要的独立父包和配套 FK。`digest` 是前一轮 splice 的数组内容摘要。父包须位于数据根下。初次盘点与验收都会重放先前的增量，核对独立包、时钟、相机和父摘要。旧阶段的实现标识只能在明确固定的祖先重放中使用。常规 `--resume` 仍要求本轮实现和全部输入一致。保留原始父包、每轮清单及清单引用的输入与输出。

### 材料与归属复核

```powershell
python -B -m rinkspace local-refine materials --requests $sourceList --out $images
python -B -m rinkspace local-refine materials --requests $adjudication --out $images
```

第一轮按 `groups` 分组流式读取同源整数 PTS。每项有 `frame`、`pts`、绝对像素矩形 `box`（右下开区间）及 `raw`。源视频、观测轨迹与相机都要在 `assets` 内按摘要绑定。裁切保留未标注的 PNG。每条线的法向亮度剖面按 `radius_px` 展开，同时报告有效像素数。越界位置无值，亮度剖面本身不判定材料。

下一轮的 `previous` 指向上一版 Materials 索引，`choices` 逐条声明原始编号、侧别、材料、判读理由及图像摘要。每条理由必须绑定当帧原图，可补充邻图。关联竞争禁止同一实体边重复认领。短投影、支架、反光和不明材料不提供钢刃方向。独立判断保留所有原始观测，变更拟合权重必须在请求中显式给出。把最终索引同时列入 `materials` 与 `assets`，审阅页会按 PTS 展示判读。

### 近端约束与同组比较

在 contact_transfer 窗显式声明 `allow_proximal` 和 `leg.both`、`pelvis`、`spine`。先提供独立的单侧锁髋对照。挑战项通过相同的 `side`、`profile`、滚动与采样参数、`locked` 和 `after` 指向该对照，另给 `swivel_degrees`。对照确有不可达、穿冰、硬碰撞、软表面越限、支撑或运动学退化才启动。普通像素残差与数值失败均不解锁。未触发的方案记为未决，保留原因。

绕对侧髋与脊柱基点的连线施加平滑微旋，反向补偿支撑髋与脊柱，使两处锚点及其下游朝向在曝光节点保持不变。仅在窗内写入增量，额外检查骨盆位移和旋角、上身位置与方向、支撑刃高度及材料点横移变化上界。连续曲线上的补偿有插值误差，按策略 `proximal_limits` 逐项拒收越界方案。保护动作和抓刀区仍由不可写掩码隔离。可在任务中给出 `dynamic_budget`，限制单段及累计新增双足离冰毫秒数与相邻鞋体转角峰值增量。

`material_projection` 可给出独立测量轴、沿轴坐标与鞋体材料点，`material_sigma_px` 控制该项拟合尺度。缺测保留为空。比较直接段时默认使用中位数，预设 `decision_stat=p95` 时按相同样本比较尾部，同时要求均值增加不超过 `max_mean_increase_px` 和观测不确定度。接触目标 `contact` 仅计已知接触状态的去重冲突数。必须是严格子集，分脚新增冲突在执行验收时继续拦截。

### 回归复现

`python -B scripts/verify_local_refinement_phase2b.py --repo <只读登记仓> --data <数据根> --out <任务输出根>` 在 phase2b_final 子目录建立回归，按上述 CLI 解析和执行各阶段。可用 `--case wang` 或 `--case okada` 分开执行，用 `--report-only` 在两者完成后重新校验并生成汇总和受控上肢回归。历史范围、读点策略、搜索尺度与期望仅放在回归脚本和测试夹具中。阶段 III 可以从本轮的逐行残差、候选配方、失败证据和对应原片索引选择复核窗口，在新的 run 里提交经确认的关联及动作保护依据。
