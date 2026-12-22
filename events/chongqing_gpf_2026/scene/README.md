# 重庆 2026 · 青年女单短节目场地

**当前建图入口**　[第四版低机位、右端 ISU 与超长焦验收](extension.md) · [工作参数与 135 张原片曝光](geometry_v4.json)。按安卡拉的等权平方偏差法统一换算为 60.217 × 29.558 m。

[第三版尺度、官方图案及主解](refinement.md) · [第三版参数与原片绑定](geometry_v3.json)

[第二版尺度对照](precision.md) · [第二版两套条件解](geometry_v2.json)。以下保留第一版接口与对照。

[几何与位姿](geometry.json) · [观测登记](observations.json) · [媒体绑定](../source_jw_sp.json)

第一版条件几何。按 [ISU 成绩页](https://results.isu.org/results/season2627/gpf2026/)的场馆及[本届场地资料](https://natubunko.net/compe/2026/12/gpf2026.html)采用 60 × 30 m 名义尺度。原点在接冰平面中心。以 F0 为准，+X 向红幕端，+Y 向远长边，+Z 向上。右手系，长度单位 m。场景绑定本次转播的布置时期，跨节目先复核。旧调查的板顶原点和单径向初值保留在原调查目录。

## 读取

从仓库根运行。建议使用项目环境。完整调查、原图、原始读数和二进制求解输入均在 AssetStore 数据根下。

```python
import json
from pathlib import Path

import numpy as np
from rinkspace.storage import AssetStore
from rinkspace.rink_bundle import board_surface, project, unproject

scene = json.loads(Path("events/chongqing_gpf_2026/scene/geometry.json").read_text("utf-8"))
root = AssetStore(Path.cwd()).data / scene["data_relative"]
surface = scene["boards"]
xyz = board_surface([0., 12., -25.], 0., surface["shape"], surface["length"])
pose = next(x for x in scene["cameras"]["poses"] if x["pts"] == 1154000)
uv = project(pose["q11"], xyz)
xy = unproject(pose["q11"], uv)
print(root / "index.html")
```

主解按 f616 原轨时基 1/1000 的整数 PTS 查位姿。固定全景多个时刻按 fixed_pose_aliases 指向同一个位姿。q11 为相机中心三维、世界到相机旋转向量、像素焦距、径向 k1 与 k2、有效主点 cx 与 cy。焦距和主点均在原图像素域。投影只在相应时刻及可见视场使用。预测轮廓允许穿过遮挡区域。观测准入另行记录。

接冰边界以 s 表示，远长边中点为零，俯视顺时针。board_surface 的 offset 参数沿法线向外为正。kind 0 为接冰线，1 为发光上沿，2 为背面剪影。上沿高约 1.197 m，圆角半径约 8.464 m。三处开口与两边广告分层。相同广告位于两面，电子屏的实例需要同时绑定时段和方向。冰面光学轮廓在 Z=0，按奇偶规则填充。可用于匹配初始化，弱色及反射区保留范围误差。

## 复算主解

```powershell
$env:PYTHONPATH = "src;."
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$root = & .\.venv\Scripts\python.exe -B -c "from pathlib import Path; from rinkspace.storage import AssetStore; print(AssetStore(Path.cwd()).data / 'events/chongqing_gpf_2026/qa/jw_sp_map')"
& .\.venv\Scripts\python.exe -B -m rinkspace rink-bundle (Join-Path $root 'map_inputs.npz') --out (Join-Path $root 'local_refit.npz')
```

输出文件须为新文件。主解可与 map.npz 的 c、shape、views 数组比较。输入内 camera_prior、shape_prior 是正则中心，scales 为参数先验尺度，0 表示固定，initial 是较早一轮的起点。uv_i、kind_i、sigma_i、pts_i 按位姿序号组成围挡法向读数。ties 各列依次是两个位姿的零基索引、两对原片 UV、噪声尺度。tie_pts 为两端实际原片 PTS，tie_region 为图案区域。源哈希、读点组及保留文件索引见 observations.json。原片、调查目录和大型产物保留在数据盘。

主解有 23 个原片时刻、19 组位姿、12,803 个围挡点和 25,014 对冰标对应。两向像素回投合并中位 0.319 px，P95 1.367 px。落冰间距中位 11.5 mm，P95 47.4 mm。放开宽度后，中央冰标位置中位移动约 89 mm。近景和低机位额外检查见数据目录的 README.md 和 projection.json。独立尺度和右端长焦精度是后续重点。
