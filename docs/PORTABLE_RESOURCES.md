# 历史资源解析与配置模板

当前版本请使用 [AssetStore 配置](../MAINTENANCE.md#配置外部输入与输出)。下列工具和测试链接到历史提交 55ebfc07，示例仅适用于当时的源码。

本页说明独立资源路径模板工具 [resource_registry.py](https://github.com/gsbetablocker/RinkSpace/blob/55ebfc07cc4e1bae2a3a9f560586adf0de467dd7/src/rinkspace/resource_registry.py) 与 [prepare_portable_profile.py](https://github.com/gsbetablocker/RinkSpace/blob/55ebfc07cc4e1bae2a3a9f560586adf0de467dd7/scripts/prepare_portable_profile.py)。常规外部数据盘配置见 [MAINTENANCE.md](../MAINTENANCE.md#配置外部输入与输出)。

## 功能与边界

- `resource_registry.py` 将历史绝对路径、`@project/` 与 `@data/` 前缀解析到显式指定的项目根目录与外部数据盘根目录，结合存储映射与保全清单校验路径边界、别名唯一性及 SHA-256（只读解析，不修改原 JSON 或环境变量）。
- `prepare_portable_profile.py` 为指定历史 profile 生成资源模板（输出至 `configs/portable/`，具化解析结果写入外部数据盘 `runtime_tools/repository_validation/portable_profiles/`），保留赛事、源时钟、续算身份等非路径配置字段。

## 已保存模板样本

| 模板文件 | 对应历史配置 |
|---|---|
| [okada_named66.resources.json](../configs/portable/okada_named66.resources.json) | 2026-10-11 `okada_named66` 地址映射样本 |
| [strict_v6_source_fit_20261013.resources.json](../configs/portable/strict_v6_source_fit_20261013.resources.json) | 2026-10-13 `strict_v6` 资源与策略元数据快照 |

## 历史调用方式与测试

~~~powershell
python -B scripts/prepare_portable_profile.py template --metadata-only --profile events/ankara_2026/programmes/okada_mei_sp/strict_v6_source_fit_20261013.json --output configs/portable/strict_v6_source_fit_20261013.resources.json
~~~

`--metadata-only` 直接读取清单中登记的预期 SHA-256（仅对 profile 本身计算哈希）；去掉该参数则完整读取目标大文件核验哈希。单元测试见 [test_resource_registry.py](https://github.com/gsbetablocker/RinkSpace/blob/55ebfc07cc4e1bae2a3a9f560586adf0de467dd7/tests/test_resource_registry.py)。
