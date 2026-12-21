# 抓取位姿与运动规划的接口

工程使用独立的 ROS 1 应用包，将腕部深度观测、网络推理和规划事务关联到同一帧。以下对比 Kinova 示例与本项目入口。

## 参考示例与候选生成

[上游 pick_place.cpp](../reference/kinova-ros/kinova_moveit/kinova_arm_moveit_demo/src/pick_place.cpp) 中，`main` 构造 `PickPlace`，构造函数第 84–89 行依次调用位姿、关节定义和 `my_pick`。`define_cartesian_pose` 第 436–448 行给出固定笛卡尔位置、欧拉角和夹爪对齐参数。`define_joint_values` 第 454 行起设置固定关节目标。这是会尝试执行的上游示例，默认型号也与本项目不同，切勿当作任务入口。

当前 [CMakeLists.txt](../CMakeLists.txt) 不编译或启动 `reference/`，也没有复制它的抓取角度到配置。新任务从观测实时生成候选，无固定角或固定腕关节兜底。只有用于复现的合成相机、测试输入、模型连杆变换、现场测量和 SRDF 待机位具有预设几何意义。

## 旧接口与当前调用链

| 原有线索 | 接入方式 |
| --- | --- |
| YOLOv8 脚本发布 `/yolov8/BoundingBoxes`，旧 GraspNet 封装监听 `/yolov5/BoundingBoxes`。原点云回调没有消费 ROI，单个 Pose 输出缺时间戳及帧名 | 从同一帧调用本地 Ultralytics 和 DINO，再把观测、掩膜、相机内参与变换一起传给网络。没有改动旧发布者和消息包 |
| 旧深度脚本只展示中心像素坐标。另有手眼示例设置为固定相机 | 使用前景连通域和桌面估计。默认腕部相机，按时间戳组合末端、相机和工具变换。支持明确选择固定相机 |
| `kinova_path_planning_graspnet.py` 的主程序到等待模型接入的注释为止。历史工作站返回的 JSON 和配套观测未在快照中发现 | 使用本地 RealSense 权重和外部基线，直接返回同一观测内的 6-DoF 候选。三指转换后交给统一任务预演 |
| MoveIt 配置中传感器管理器未完整接入深度图，默认关节话题有型号差异 | 独立服务用本体过滤和占据树更新同一规划场景，读取场景后按阶段规划。显式提供正确关节源 |
| Kinova 的动作取消可能发送空轨迹，原控制器可能越界访问或误解负速度 | 提供[专用控制器补丁](driver.md)供独立副本评估，硬件入口核验补丁心跳、控制器和反馈。原驱动源树保持原样 |

### 文件分工

- [arm_task.py](../scripts/arm_task.py) → [cli.py](../src/robocup_grasp/cli.py) 解析输入，先隔离执行模式，再选择离线文件、仿真或 ROS 后端。`scripts/capture_rgbd.py` 和 `scripts/calibrate_handeye.py` 支持现场只读记录与外参求解。
- [ros_scene.py](../src/robocup_grasp/ros_scene.py) → [detection.py](../src/robocup_grasp/detection.py) 或 [apriltag.py](../src/robocup_grasp/apriltag.py) → [geometry.py](../src/robocup_grasp/geometry.py) → [graspnet_adapter.py](../src/robocup_grasp/graspnet_adapter.py) 或几何候选。首次多物体选择后，将锁定中心按新腕部视角重投影，再用三维位置、大小、长轴与接触位姿复核。放置后按新落点复核。
- [validation.py](../src/robocup_grasp/validation.py) 检查放置空间、设备参数及指位。[scene_octomap.cpp](../src/scene_octomap.cpp) 与 [occupancy.hpp](../src/occupancy.hpp) 更新占据地图。[plan_stage.cpp](../src/plan_stage.cpp) 在私有场景内检查含载荷的全臂路径、IK、碰撞、关节跳变和时间参数。
- [task.py](../src/robocup_grasp/task.py) 共用完整预演与执行顺序。[offline.py](../src/robocup_grasp/offline.py) 和 [simulator.py](../src/robocup_grasp/simulator.py) 提供离线与运动学环境。[ros_backend.py](../src/robocup_grasp/ros_backend.py) 处理 ROS 反馈，仅硬件模式创建 [kinova.py](../src/robocup_grasp/kinova.py) 的动作客户端。
- `srv/` 定义建图与分段规划事务。`launch/` 分开无执行规划、碰撞探针、场景服务和需显式启用的硬件控制器。`tests/` 包含单元、状态机故障注入、消息及独立建图测试。`docs/results/` 保存本次实测结果。

### 上游与范围

Kinova 的原始示例、描述和规划配置摘录保留在 [reference](../reference/kinova-ros/)，其来源及版本见 [依赖说明](../DEPENDENCIES.md)。应用只负责固定基座上的抓放。
