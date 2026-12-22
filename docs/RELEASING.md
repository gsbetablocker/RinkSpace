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

<a id="web-release"></a>
## 从网站回到科研输入

在主仓使用 `web-release`。本机配置沿用[节目库](../MAINTENANCE.md#programme-db)的网站路径和外部数据根。发布记录保存在数据盘的 `workbench/releases`，文件按内容复用研发快照库。记录可能包含本机路径、未公开数据和源码，只供内部恢复。对外提供的单节目 ZIP 仍按上文生成。

**查一套节目**。用网站路径里的节目名查归档。前 12 位归档 ID 可用于下列命令，若有冲突则使用完整 ID。

~~~powershell
python -m rinkspace web-release list --slug jin-shuxian-ankara-2026-sp
python -m rinkspace web-release show <归档ID>
python -m rinkspace web-release verify <归档ID>
python -m rinkspace web-release restore <归档ID> --sources
~~~

恢复总会新建目录。`web/dist/programs` 里有原来的报告、回放和清单，`research` 里有找到的登记和输入。附带的公开包位于 `cpu`。`--sources` 额外恢复归档当时的双仓源码、绑定的生成实验源码及验证通过的复算源码包，分别保存在 `capture` 和 `verified`。用原研究报告与网站的公开措辞规则核对公开 JSON，可以原样取回文件，无需运行旧代码。原片、外部模型及本机动态库沿用原存储配置。

**更换网站版本时**，由维护助手在覆盖旧文件前归档一次，导出并更新本地目录后再归档一次。相同运动参数下只改标注、报告、网页资源或源码也会得到不同记录。重复归档相同内容复用原 ID。首次接管可用 `history` 保存当前构建之外的旧目录，加 `--git` 还能找回同一目录里已被替换的旧清单和报告。`show` 里的 `website_history` 记录曾包含该清单的提交，`missing` 列出无法按当时文件或哈希找回的资源。找回旧运动包后，用 `python -m rinkspace web-release link-motion <参数文件.npz>` 按完整 SHA-256 补充对应历史版本。补充证据单独登记，原记录和节目指针保持不变。

~~~powershell
python -m rinkspace web-release history --git
python -m rinkspace web-release capture --slug jin-shuxian-ankara-2026-sp
python -m rinkspace web-release verify <归档ID> --current
~~~

- 省略 `--slug` 时归档本地目录的全部节目。已核验过公开 ZIP 时，加 `--cpu-dir <包目录>` 对照五份输入和 SHA256SUMS。若观测包未自动找到，用 `--bundle <文件>` 指定同一节目的文件。
- 自动关联唯一匹配的分析实验。若有多个候选，单套可加 `--experiment <实验ID>` 指定来源。只有报告哈希、节目、源码及输入状态通过核对才会接受。未绑定时，双仓快照只表示归档时的状态。
- `verify --current` 同时对照网站目录、元数据及本地资源。经授权发布后才运行 `python -m rinkspace web-release observe` 读取官网。整套资源和目录条目一致才登记线上核对时间。差异会列出文件名并返回非零，核对记录保存在 `checks`。这些命令均不会上传、部署或改动节目指针。

**复算网站报告**。公开 CPU 包可按前文单独复算。安卡拉的网页报告还使用相机视线和原始观测，须能访问登记中的原片、场地和本机求解库。以下命令在新目录运行指定的本机 Git 提交，请只选择可信的完整提交号。

~~~powershell
python -m rinkspace web-release recompute <归档ID> --ref 55cf692ab27c760ba34d1da77a63d5b48d8c4451
~~~

`raw_json` 和 `public_json` 比较每个字段和值，`raw_bytes` 和 `public_bytes` 还要求序列化字节相同。复算成功的提交可用于重现结果，原始生成提交仍以生成实验为准。使用独立时钟和裁切流程的版本先恢复材料单独复核，保留原始 PTS 与时基。
