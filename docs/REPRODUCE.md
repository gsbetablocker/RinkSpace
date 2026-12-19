# Reproduce a programme report · 复算节目报告

The CPU report uses the published trajectory, camera identity and event annotations. No footage, GPU or licensed body template is needed for this calculation. Use a fresh directory, Git and Python 3.11. The commands below use PowerShell. For usage terms see the [licence statement](../LICENSE.md).

<a id="small-checkout"></a>
## 1. 只取一个示例

如果已经拿到单节目 ZIP，可以跳到[核对摘要与解压复算](RELEASING.md#读者拿到-zip-后)。

在新目录执行。已有完整仓库的读者从第 2 步开始。稀疏检出会改变当前副本中可见的文件，因此建议为试用单独克隆。下例只取源码、基础测试、公开清单和冈田节目的五份输入。全历史参数、原片和 LFS 模型都不参与此示例。

~~~powershell
git clone --filter=blob:none --depth 1 --sparse --branch rebuild https://github.com/gsbetablocker/RinkSpace.git RinkSpace-demo
Set-Location RinkSpace-demo
$d = 'events/ankara_2026/programmes/okada_mei_sp'
git sparse-checkout set --no-cone '/*' '!/*/' '/src/' '/tests/' '/events/ankara_2026/public_results.json' "/$d/body_provisional_final_1217b.json" "/$d/body_provisional_final_1217b.npz" "/$d/body_events_v4.json" "/$d/s14_boards_1118.json" "/$d/camera_lane4_side_1118.npz"
git rev-parse HEAD
~~~

记录最后一行的提交号。复算其他节目时，按[结果清单](../events/ankara_2026/public_results.json)的 `current`、`parameter`、`events`、`camera_registration` 和 `camera_parameter` 五个字段取文件，路径以清单所在目录为基准。

## 2. 建立单独的 CPU 环境

~~~powershell
python -m venv ../rinkspace-env
$py = (Resolve-Path ../rinkspace-env/Scripts/python.exe).Path
& $py -m pip install -e ".[dev,reports]"
& $py -m rinkspace doctor
& $py -m pytest tests/test_geometry.py tests/test_motion.py tests/test_mosaic.py tests/test_demo.py -q
~~~

The four test files exercise synthetic inputs. In a full checkout on Windows x64, the [Python 3.11 CPU lock](../environments/requirements-cpu-validated-windows-lock.txt) pins the reference dependencies, including PyAV 17.1.0 and SciPy 1.17.1. See [environment setup](../environments/README.md) for the isolated installer. `doctor` reports FFmpeg availability for media tasks. This report reads numerical files only.

## 3. 生成 HTML 与 JSON

~~~powershell
$index = 'events/ankara_2026/public_results.json'
& $py -m rinkspace programme-analytics --public-index $index --programme-id okada_mei_sp --output-dir ../okada-report
~~~

Open `../okada-report/report.html` locally. Check `provenance` in `analysis_report.json` against the table before interpreting the plots. The native input clock controls the calculation. The chart samples are for display.

| Field | Expected value for Mei Okada |
|---|---|
| `programme_id` / `frames` | `okada_mei_sp` / 8,329 |
| `parameter_sha256` | `25c5cd00ff7c2859ee923a7c9477cf91af4e8202ff72c05fb1893093218e5030` |
| `time_base` / `source_pts_range` | `[1,12800]` / `[283136,2415104]` |
| `clock_policy` / `duration_s` | `native_integer_pts` / 166.56 |
| `has_camera_los` / `metric_scale_verified` / `accuracy_accepted` | `false` / `false` / `false` |

报告检查相机文件的身份。示例不加载相机光心进行视线分解，也不传入额外观测包。首页图从 `timeline` 取 `com_x_m`、`com_y_m`、`speed_kmh` 和 `t_prog_s`，按 30 秒分段着色，以 `lower_body_inferred` 标记虚线。时间原点为本节目人体段首个原生 PTS。质心投影和冰刀接触点是两种不同的量。

### 如何读这些数值

- SP 表示短节目，FS 表示自由滑。一次原生曝光对应原片上的一个图像采样时刻，由整数 PTS 和时基共同定位。
- 冻结场地表示相机或人体拟合时沿用已登记的冰场几何。采用参考尺寸换算米制后，距离和速度仍依赖这一尺度假设。
- 下半身推断标记指出需要借助模型补足的信息。`provisional_final` 表示当前指定版。独立尺度和精度验收分别看 `metric_scale_verified` 和 `accuracy_accepted`。

## 4. 按原片 PTS 查询三维坐标

这一步需要完整源码中的 `calibration/` 目录。在仓库根目录使用上面的 Python 环境。下例读取冈田节目首个曝光、两个曝光的中点和下一个曝光。

~~~powershell
& $py -m calibration.program_tracking.body_tracking.registered_motion $index okada_mei_sp --pts 283136 283264 283392
~~~

输出包含原片时基、参数摘要、质心坐标 `com_m` 和双鞋节点 `shoe_nodes_m`，单位为米。帧间值由登记轨迹插值。这里使用公开清单，继续拟合及本机 3D 启动器使用各自的工作索引。

## 5. 故障定位与完整流程

| 现象 | 检查 |
|---|---|
| 缺少文件 | 从同一提交补齐该节目清单列出的五个文件。请保留其他稀疏检出规则 |
| SHA-256、节目或时钟不一致 | 核对轨迹、动作标注、相机和登记版本。不要用另一套节目或重新编码的视频替换输入 |
| 缺少 SciPy | 在运行命令的同一个解释器安装 `.[reports]` |
| 本地回放缺少工作参数或网格 | 查看 [3D 播放器](RESULTS_3D_PLAYER_ZH.md) 和[数据盘配置](../MAINTENANCE.md#配置外部输入与输出)。播放与继续拟合需要外部资源 |
| 需要从原片重建 | 依次核对[原片来源](GITHUB_REVIEW.md)、[时钟与场地](rink_model/BUILD_SPEC.md)、[机位分镜与相机](PTZ_RECONSTRUCTION.md)、[人体与鞋刀](../calibration/program_tracking/body_tracking/README.md)、[逐曝光与帧间验证](VALIDATION.md) |

完整源码中的开发者仍可使用 `programme-analytics --motion … --events …`，按需再提供 `--camera-registration` 或 `--bundle`。这些参数与 `--public-index` 分开使用。显式输入检查来源、节目、时基和动作区间。若旧标注中没有节目 ID，请显式传入 `--programme-id`，或使用已核对登记的公开清单。公开清单还固定各版本的参数与标注摘要。替换运行目录里的工作版不会改写已登记的公开版本。

[返回项目首页](../README.md) · [五套可复算的节目与版本](../events/ankara_2026/README.md)
