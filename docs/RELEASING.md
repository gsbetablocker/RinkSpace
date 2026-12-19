# 从指定提交生成单节目复算包

每个 ZIP 只包含一套节目的输入。读者可以在 CPU 上重算离线运动学报告。原片、人体模型、训练权重、本地工作轨迹和回放网格不会打包。内容沿用[现有许可声明](../LICENSE.md)和[分项说明](LICENSING_REVIEW.md)。

## 读者拿到 ZIP 后

先将 ZIP 的 SHA-256 与发布说明中的 `SHA256SUMS` 核对。将一个 ZIP 解压到新目录，打开 `REPRODUCE.txt`。每个包都有自己的源码和节目 ID。以冈田芽衣的包为例，在解压目录使用独立的 Python 3.11 环境。

~~~powershell
python -m venv ../report-env
$py = (Resolve-Path ../report-env/Scripts/python.exe).Path
& $py -m pip install --require-hashes -r environments/requirements-cpu-validated-windows-lock.txt
& $py -m pip install ".[reports]"
& $py -m rinkspace programme-analytics --public-index events/ankara_2026/public_results.json --programme-id okada_mei_sp --output-dir ../okada-report
~~~

哈希锁适用于 Windows x64。其他平台可跳过锁文件安装，用 `.[reports]` 解析平台依赖。查看 `../okada-report/report.html`，并在 `analysis_report.json` 中核对 `provenance`。结果的精度边界见[验证标准](VALIDATION.md)。

压缩包保持源码提交中的公开索引原样，实际附带的单套输入见 `RELEASE.json`。引用时写出项目名、完整提交号、节目 ID、运动参数 SHA-256 及数据来源。软件版本、场地版本和轨迹登记分别记录。例如提交 `63233ca9` 使用软件 `0.4.0` 和共同场地 `lane4_side_1118`，其中金书贤短节目使用 `1219` 登记。

## 维护者生成与核对

在有 Git 对象的源码检出中运行[发布工具](../scripts/public_release.py)。使用已安装 `.[dev,reports]` 的解释器。包和报告写入仓库外的新目录，本机按[存储配置](../MAINTENANCE.md#配置外部输入与输出)指定数据盘。

~~~powershell
$ref = git rev-parse HEAD
$index = 'events/ankara_2026/public_results.json'
$data = python -c "from rinkspace.storage import configured_data_root; print(configured_data_root('.'))"
$out = Join-Path $data "releases/$ref/okada_mei_sp"
python -B scripts/public_release.py build --ref $ref --index $index --output $out --programme-id okada_mei_sp
python -B scripts/public_release.py verify --ref $ref --index $index --output $out --programme-id okada_mei_sp
Get-Content (Join-Path $out 'SHA256SUMS')
~~~

两条命令都省略 `--programme-id` 时，工具按所选提交的公开清单为每套节目各建一个包。使用新的输出目录。`verify` 的选择范围应与 `build` 一致。

- `build` 只读选定提交的普通 Git 文件，不取工作区或暂存区的改动。每次生成先核对原片身份、相机、场地、人体参数、时钟和动作标注。遇到未展开的 LFS 指针或缺失输入会停止。工具拒绝覆盖已有输出目录。
- `RELEASE.json` 保存完整提交、源时钟、登记状态、外部人体模型标识及每个有效载荷文件的 SHA-256。`SHA256SUMS` 保存每个 ZIP 的摘要。包名中的提交前缀区分同一软件版本的不同快照。
- `verify` 使用当前版本的打包工具从指定提交重新读取期望内容，逐项对照 ZIP 文件名、成员、字节和外部校验清单。校验历史分发时，保留生成时的工具版本。失败时检查输入和输出目录，修复后换新目录重建。
- 两个命令都不会改写 Git、生成标签或访问 GitHub 发布接口。稀疏检出中缺少的 Git 对象可能需要由 Git 补取。

## 发布前检查

1. 核对[节目状态](../events/ankara_2026/README.md)、依赖锁、已知局限和[变更摘要](../CHANGELOG.md)。确认每套输入的来源与分发范围。排除仍在修订的节目。
2. 固定提交，生成并验证全部包。在空数据目录逐包独立安装和复算，比较每份报告。自动检查会验证全部节目，并对一套实际 ZIP 复跑解压路径。
3. 逐项对照[参考结果](../events/ankara_2026/report_reference.json)。提交、环境和数据有意调整时，保留前版依据，说明变更原因、影响的指标和退步，再更新参考记录。
4. 通过检查后准备发布说明，列出源码提交、包名、校验清单、数据版本、环境、已知失败和引用方式。正式发布时让标签指向同一提交。已发布的文件如需修正，使用新的版本记录。

| 项目 | 回归判据 |
|---|---|
| 来源、参数、相机、标注、整数 PTS、时基、曝光数 | 严格一致 |
| 推断、身份存疑、几何复核计数与精度状态 | 严格一致 |
| 有效滑行平均速度 | 差值至多 0.01 km/h |
| 峰值速度、有效滑行距离 | 差值分别至多 0.1 km/h、0.1 m |

浮点阈值取对应指标最后一位显示精度，用于发现计算变化。空间精度与接冰仍按原片逐曝光及帧间时刻复核。

[项目进展](../ROADMAP.md) · [轻量检出](REPRODUCE.md) · [反馈与开发检查](../CONTRIBUTING.md)
