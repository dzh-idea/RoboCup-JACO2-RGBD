# 静止采集与离线回放

[capture_rgbd.py](../scripts/capture_rgbd.py) 只订阅相机、关节反馈和 TF。它与在线任务共用 [Capture.snapshot](../src/robocup_grasp/ros_scene.py) 的对时、校正和坐标变换代码。采集进程不会启动相机或机器人驱动，不创建运动、夹爪或底盘客户端，不更新 MoveIt 场景。

## 开始前

在已构建并加载本包的 ROS Noetic 环境中，从项目根目录操作。设备或数据源应已由现场人员准备好。使用含 `rospy`、`message_filters`、`tf2_ros`、`cv_bridge`、`moveit_msgs` 和本包生成的服务类型的 Python。标定采集还需 OpenCV 的 `cv2.aruco.ArucoDetector`，见[视觉依赖](detection.md)。采集无需运行 move_group 或加载神经网络。

核对 [arm.example.yaml](../config/arm.example.yaml)，将现场配置保存在 `config/arm.local.yaml`。必须填写 `frame`、`optical_frame` 及本次所用话题。通过消息头核对实际彩色光学系、时间戳和图像尺寸。确认参考系固定，时钟同步，彩色相机内参与当前分辨率匹配。自然图像使用原始彩色流与对应 `CameraInfo`，不要给已校正图像再次应用非零畸变系数。

| 配置 | 模板话题 | 使用范围 |
| --- | --- | --- |
| `color` | `/camera/color/image_raw` | 两种模式，都转为 RGB8 |
| `info` | `/camera/color/camera_info` | 两种模式，需逐帧时间戳、K 和 D |
| `joint_states` | `/j2s7s300_driver/out/joint_state` | 两种模式，读取七个臂关节的位置，单位 rad |
| `depth` | `/camera/aligned_depth_to_color/image_raw` | 单帧回放，需已对齐彩色光学系 |

## 采集 25 组眼在手标定数据

将标签固定在世界系，保持腕部相机安装不变。设置 `mount: eye_in_hand`，填写实测的 `apriltag.family`、`apriltag.id` 和 `apriltag.tag_size`（米）。此时不需要 `T_ee_camera`、`calibration_verified`、物体尺寸或深度尺度。须已有参考系到 `j2s7s300_end_effector` 的动态 TF 与实测关节反馈。

```bash
python scripts/capture_rgbd.py --mode handeye --config config/arm.local.yaml --count 25 --out captures/handeye.npz
python scripts/calibrate_handeye.py --samples captures/handeye.npz --out config/handeye.local.json
```

每次由操作员按现场规程选定不同姿态，确认静止后按一次回车。拒绝的样本不计数，查看错误并处理后再次按回车。程序不提供自动换位操作。采样覆盖多个不平行的旋转轴，每帧必须能唯一识别同一标签并通过 PnP 检查。默认采集 25 组，`--count` 可增加。保存后按[手眼标定说明](apriltag.md)检查解算残差并独立复核。

## 采集一帧供任务回放

确认相机外参已独立核验，相关 TF 已生效。填写 `calibration_verified: true` 及安装方式对应的 `T_ee_camera` 或 `T_world_camera`。设置 `depth_scale` 为每原始单位对应的米数。16UC1 按实测比例，32FC1 的米制数据用 1.0。确保当前画面包含目标、支撑面和计划放置区域。

```bash
python scripts/capture_rgbd.py --mode replay --config config/arm.local.yaml --out captures/scene.npz
python scripts/arm_task.py --mode offline --config config/arm.local.yaml --sample captures/scene.npz --target 水瓶 --detector joint --generator geometry --place 0.37 0.22 0 --out runs/replay.json
```

上述放置点仅演示参数格式，需替换为实测参考系中的物体底面中心和支撑面高度。回放命令还需要完整的任务配置与双模型文件。该命令只计算回放几何与候选，未运行 MoveIt，也不会执行轨迹。

## 数据与拒绝条件

- 每次回车后收集一段新反馈，再接收新图像。图像拍摄前至少 0.25 s 和拍摄后至少 0.10 s 须有连续关节反馈。默认任一关节在窗口内的变化范围不得超过 0.003 rad，连续轴先解缠。消息间隔大于 0.11 s、反馈过期、缺失关节或时钟回退时拒绝。这个检查只反映测量窗口内的反馈，不能保证现场安全。
- 相机流使用近似时间同步，时间差由 `tf_tolerance` 限定。彩色图、内参和对齐深度使用相同光学系与分辨率。按彩色图采集时刻查询 TF，另查 [TF 链可用时间范围](https://github.com/ros/geometry2/blob/noetic-devel/tf2_py/src/tf2_py.cpp) 排除只有静态变换的腕部链。若有畸变，按相同映射对 RGB 线性插值、深度最近邻插值。超时、无效内参、坐标不符或有效深度为空均不录入。
- 标定 NPZ 含逐帧 `rgb`、`K`、`T_world_ee`、`stamp`、`tf_stamp`、`reprojection_px` 和标签元数据。单帧 NPZ 含 `rgb`、`depth`、`K`、`scale`、`T_world_camera`、`T_world_ee`、`stamp`、`depth_stamp` 和 `tf_stamp`。标定的 `tf_stamp` 对应末端，回放对应相机。两者均另存 `ee_tf_stamp`、`info_stamp`、`joints`、`joint_stamp`、`frame` 和 `optical_frame`。时间单位为秒，坐标变换的平移单位为米。
- 全部样本通过后才创建新 NPZ 文件，不覆盖已有录包。按 `q` 后回车或 Ctrl+C 取消，未完成的一组数据不会保存。原图及外参保留在本地，`captures/` 和 `*.npz` 已忽略。

本轮通过模拟消息和 TF 检查了采集与校正分支、静止判定、异常拒绝以及两种 NPZ 的下游读取。当前 Windows 环境未运行 ROS 订阅、相机或真实设备采集。
