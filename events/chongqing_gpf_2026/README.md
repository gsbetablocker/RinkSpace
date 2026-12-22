# 重庆 2026 GPF / JGPF

当前工作底图采用[第四版](scene/geometry_v4.json)，[冻结清单](scene/frozen_v4.json)记录原片、几何与 20 份关联数据的哈希。首套节目为 [Yuxuan LIU 青年女单短节目](programmes/liu_yuxuan_sp/README.md)，正式相机范围 19:37.600–22:33.333。

刘玉萱青年组女单短节目[人体轨迹暂定最终版 glide24](programmes/liu_yuxuan_sp/body_provisional_final_1221.json) 于 2026-12-21 登记，采用冻结相机 v4 和原片、运动双时钟。节目从 F35529 开始，原片时间 19:44.300。

冈田芽衣青年组女单短节目[人体轨迹暂定最终版 v9](programmes/okada_mei_sp/body_provisional_final_1221.json) 于 2026-12-21 登记，采用冻结相机 v3。[动作时钟回放](programmes/okada_mei_sp/START_MOTION_3D.cmd)保留补接开场，节目零点为原片 37:53.267，结束定姿为 40:41.233。运动学统计采用 F68213–73237 的原拟合。

Hana BATH 青年组女单短节目[人体轨迹暂定最终版 v6](programmes/bath_hana_sp/body_provisional_final_1221.json) 于 2026-12-21 登记，采用冻结相机 v1。[运动时钟回放](programmes/bath_hana_sp/START_MOTION_3D.cmd)保留 0.640 秒补接开场，原片 44:14.867 至 47:02.300。[运动学复审](programmes/bath_hana_sp/body_review_v6.md)采用 F79665–84669。

首份素材为 [Skating ISU 青年女单短节目整场](https://www.youtube.com/watch?v=Ts3DB67xTaQ)。[原片登记](source_jw_sp.json) 中媒体及调查路径相对于 `AssetStore(Path.cwd()).data`，由本机存储配置解析。使用 `analysis_stream` 的原生整数 PTS，时基为 1/1000 秒，F0 至 F112199。音视频合并件的图像时基为 1/16000 秒，对应 PTS 乘 16。

第一版[场地几何与复算说明](scene/README.md)已登记。数据根下的 `events/chongqing_gpf_2026/qa/jw_sp_map/index.html` 可切换原画和投影，`README.md` 汇总误差、尺度敏感性和帧率证据。

首轮调查保留在 `survey_directory` 中。分镜与机位候选见 `shots.csv` 和 `live_shots.csv`，屏区见 `screen_times.csv`。原调查的 `layout/geometry.json` 使用板顶原点，仅作初值与对照。当前[共同场景](scene/geometry.json)采用接冰平面原点。

重建逐帧索引时，给 `python -m rinkspace broadcast-survey <原片视频轨> --out <数据盘空目录>` 传入解析后的完整路径。复核既有结果直接读取 `index/frames.csv` 和 `index/summary.json`。
