# 反馈与复核

在 [Issues](https://github.com/gsbetablocker/RinkSpace/issues) 反馈时，请选择复算问题或原片读点。附上可供他人核对的最少信息即可。

- **复算问题**　附 `git rev-parse HEAD`、操作系统、Python 版本、运行命令、节目 ID、参数 SHA-256、预期与实际结果。请先从诊断文本中删去用户名、个人路径和凭据。
- **画面偏差**　附官方来源、镜头、原片整数 PTS 或原片时间、时基、观察对象和偏差方向。说明读数来自直接观察、跟踪传播还是模型推断。无需上传比赛原片、私有截图或第三方资产。

## 开发检查

[轻量示例](docs/REPRODUCE.md)用于首次运行。以下检查需要完整源码和[本批复算清单](events/ankara_2026/public_results.json)所列的五套登记文件。基础与报告测试可在 `.[dev,reports]` 环境运行。观测读取和滑行窗口测试只需 CPU。运行精修求解器仍需现有的 PyTorch 环境。

~~~console
python -m pytest -q tests/test_geometry.py tests/test_motion.py tests/test_mosaic.py tests/test_demo.py
python -m pytest -q tests/test_public_results.py tests/test_programme_analytics.py tests/test_registered_body_motion.py tests/test_github_readiness.py
python -m pytest -q tests/test_refinement_inputs.py tests/test_event_profile.py tests/test_public_release.py
python -B scripts/check_github_readiness.py --docs-only
~~~

打包检查使用本地 Git 提交。按[发布说明](docs/RELEASING.md)核对参考数据、环境与结果变化，记入[版本记录](CHANGELOG.md)。

改动数值行为时，写明输入版本、测试范围、改动前后读数和仍有偏差的时刻。更新公开节目时同步检查登记、轨迹、相机、标注哈希和[节目目录](events/ankara_2026/README.md)。本机工作版可单独更新，旧结果应能按提交和参数摘要查回。

[验证标准](docs/VALIDATION.md) · [维护说明](MAINTENANCE.md) · [现有许可声明](LICENSE.md)
