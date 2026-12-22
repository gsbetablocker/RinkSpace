# 重庆青年女单短节目场地第四版

[场地、相机与输入指纹](geometry_v4.json) · [第三版尺度和主解](refinement.md)

本版作为下一阶段的工作底图。沿用第三版 60.217120 × 29.557667 m、印刷面有效 Z = −0.022571 m 及同一来源时钟。登记 135 张原片曝光。相机中心已换算为米，时刻用整数 PTS，时基 1/1000，帧号从 0 起算。

## 变更

- 46 张低机位加入 2,925 处同版广告三维参考，6 张缺跨面支持的保留原解。允许有先验约束的有效轴比。广告面参数仅用于近侧相同图案的局部迁移，实体上沿与冰面轮廓沿用第三版。原 40 张屏面中段竖向差 +12.99 → +8.04 mm，横向标准差 25.69 → 19.31 mm，横向中位 −7.01 → −11.89 mm。另读的屏幕上沿中位 +3.73 → +0.76 mm。冰标 P95 为 0.832 → 0.771 px，冰面点距 P95 为 6.27 → 6.73 mm，接冰沿 P95 为 0.788 → 0.822 px。
- 右端 ISU 仅 U 左竖外缘内移最多 3 mm，尖端不动。受影响的独立长焦组 942 条 P95 为 1.690 → 1.444 px。全标 P95 仍为 2.836 px。轮廓以数据盘 `contours.json` 为准，官方原图仿射不含该局部修正。
- 主镜头通用先验仍是 941.4–4251.5 px。S130 另有 8 个局部初值覆盖约 4303–4691 px，不能跨段外推。6 个更长焦曝光只作复核。后段在其他镜段的 P95 可达 3.321 px，观察支持仅剩局部印刷时需要降低权重。

## 读取与复算

```python
from pathlib import Path
import json
from rinkspace.storage import AssetStore
from rinkspace.rink_bundle import refit_archive

scene = json.loads(Path("events/chongqing_gpf_2026/scene/geometry_v4.json").read_text("utf8"))
base = AssetStore(Path.cwd()).data / scene["data_relative"]
print(base / "index.html", base / "README.md")
rings = json.loads((base / scene["printing"]["contours"]).read_text("utf8"))["rings"]
anchors = {p["pts"]: p["q16"] for p in scene["exposures"] if p["use"] in ("main", "low_transfer")}
# 复算时选用数据根下未使用的输出文件名
refit_archive(base / "low/bounded_inputs.npz", base / "low/replay.npz")
```

`local_initializer` 可作该镜段的局部起点。`diagnostic`、`lens_check` 和 `transfer_check` 均不进入正式锚点。主解沿用第三版的输入和输出。低位档案可经统一的 `rink-bundle` 入口重放，求解文件使用内部长度，登记参数使用米。数据盘 `low/recompute.md` 说明如何从原画生成新增测量，`identity/README.md` 和 `zoom/recompute.md` 保存轮廓、超长焦的独立检查方法。
