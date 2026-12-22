# 重庆 JGPF 青年女单短节目 · 场地第三版

[当前第四版](extension.md) · [第三版参数与原片指纹](geometry_v3.json) · [第二版对照](precision.md) · [原始观测](observations.json)

## 采用的尺度

沿用安卡拉的 `estimate_uniform_scale` 默认值。先放开宽度、保持内部长度单位为 60，得到接冰内沿长宽比 60 / 29.451093566。再取唯一的比例系数，使换算后的两个边长与 60 m、30 m 的偏差平方和最小。

```text
k = (60 L + 30 W) / (L² + W²) = 1.0036186628638555
```

新工作尺寸为 **60.217120 × 29.557667 m**，圆角半径 8.436469 m，板高 1.188608 m。长宽比随新观测改变，统一换算保留该比例。绝对米制依赖名义场地尺寸。所有相机中心、围挡、冰标和印刷面用同一系数，像素投影不变。

沿用 F0 方向、右手系、接冰中心为原点。+X 指红幕端，+Y 指远长边。接冰面 Z = 0，印刷图案按有效 Z = −0.022571 m 投影。板顶近侧有共享的局部法向修正，节点在 `boards.upper_profile`。面内高度插值是模型假设。广告须核对该曝光的画面状态、遮挡和端点标记。

## 读图与复算

数据盘从项目根的 AssetStore 解析。整数 PTS 沿用原片 1/1000 s 时基，帧号从 0 起算。登记 JSON 中相机前三维已是米。二进制求解档案保留原单位。禁止二次换算。

```python
from pathlib import Path
import json
import numpy as np
from rinkspace.storage import AssetStore
from rinkspace.rink_optics import project_optical

scene = json.loads(Path("events/chongqing_gpf_2026/scene/geometry_v3.json").read_text("utf8"))
base = AssetStore(Path.cwd()).data / scene["data_relative"]
print(base / "index.html", base / "README.md")
row = next(v for v in scene["exposures"] if v["pts"] == 2175967)
right = scene["printing"]["parts"]["right"]
uv = project_optical(np.array(row["q16"]), np.array([right["center_xy_m"]]), scene["ice"]["print_z_m"])
```

在项目 Python 环境内用统一入口复算，相对路径由上例的 `base` 展开。输出文件名必须未使用。

```python
from rinkspace.rink_bundle import refit_archive
for tag in ["main", "low_final"]:
    print(refit_archive(base / f"{tag}_inputs.npz", base / f"{tag}_replay.npz"))
```

同样可执行 `python -m rinkspace rink-bundle <input.npz> --out <new_output.npz>`。正式归档与独立复算的每个数组完全一致。复算起点为已登记的原片读数和先验。重读记录、淘汰理由及不同版本的对照保留在数据盘。

## 使用范围与误差

- 主解共 49 个曝光、45 套相机参数、20,267 个围挡沿读数、31,935 对冰标。原 26,132 对全部保留，新增 5,873 对中 70 对缺少可辨识的印刷笔画，另存失败记录。全体双向回投中位 / P95 / 最大为 0.1245 / 0.4828 / 2.0336 px，双射线在印刷面点距的 P95 为 15.50 mm。
- 44 个变焦样本覆盖 941.4–4251.5 px。另有 18 个沿和冰标同框的曝光复核，冰标中位误差改善 15 张，P95 改善 13 张。2789.7–3434.4 px 之间缺直接采样。超出实测上限的焦距不写入曲线适用范围。
- 52 个低机位曝光逐一迁移，5,500 处图块匹配的 P95 为 0.832 px。保留旧读点时为 6.470 px。重叠图块共用证据。同版围挡的额外检查仍有约 26 mm 横向离散、13 mm 竖向偏差。
- 两端采用 ISU 官方矢量独立配准。中央图案从赛事文件提取，按冰面布局分五块配准。右端 U 的浅色区保留独立轮廓实验。统一相机无须拟合局部印刷形变。
- `exposures[].use` 区分主解、低机位迁移和 24 个补充复核曝光。只登记对应曝光，不跨切镜插值。原片、对照图、逐点数据和失败记录通过数据盘 `README.md` 索引。

## 参考材料

[ISU 官方矢量](https://www.isu-skating.com/isufavicon.svg) · [赛前公告封面](https://isu-d8g8b4b7ece7aphs.a03.azurefd.net/isudamcontainer/uploads/isunewrevamp/document/original/39a80c2cf7698aa1c5ce537e2f9f169ca84c936e850d90f86d3c2ccd1fe319be.pdf#page=1) · [赛后档案第 2 页](https://results.isu.org/results/season2627/gpf2026/gpf2026_protocol.pdf#page=2)
