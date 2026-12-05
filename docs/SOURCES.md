# 技术来源

本页列出项目在几何配准、视频时钟、视觉分割/匹配与连续优化方面的外部参考资料。设备硬件参数参考见 [PXW-Z190](camera_hardware/PXW_Z190.md)，第三方源码与权重许可核查见 [THIRD_PARTY_ASSETS.md](THIRD_PARTY_ASSETS.md)。

| 参考资料 | 对应技术领域 |
|---|---|
| [OpenCV：平面单应](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html) | `Z = 0` 冰面平面映射基础（三维围挡与人体单独建立空间几何） |
| [FFmpeg：ffprobe](https://ffmpeg.org/ffprobe.html) · [PyAV：时间](https://pyav.org/docs/stable/api/time.html) | 媒体流元数据、有理 `time_base` 与原生整数 `PTS` 解码 |
| [TVCalib](https://arxiv.org/abs/2207.11709) | 体育场馆已知线段与曲线的相机标定参考 |
| [Rink-Agnostic Hockey Rink Registration](https://arxiv.org/abs/2401.01003) | 跨冰场标线配准研究参考 |
| [BroadTrack](https://arxiv.org/abs/2412.01721) · [官方仓库](https://github.com/evs-broadcast/BroadTrack) | 广播 PTZ 相机安装、运动建模与连续场地跟踪对照 |
| [SAM 2](https://github.com/facebookresearch/sam2) · [PIDNet](https://github.com/XuJiacong/PIDNet) · [torchvision RAFT](https://pytorch.org/vision/stable/models/raft.html) | 视觉模块使用的分割特征、边缘结构与稠密光流 |
| [LightGlue](https://arxiv.org/abs/2306.13643) · [Efficient LoFTR](https://arxiv.org/abs/2403.04765) | 局部特征与半稠密图像匹配参考 |
| [SciPy：平滑样条](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.make_smoothing_spline.html) | 连续样条数值参考 |
