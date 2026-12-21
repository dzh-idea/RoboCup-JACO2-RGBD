# RoboCup · Kinova JACO2 视觉抓取与避障

[English](README.md) · 七自由度 JACO2（J2S7S300） · 三指夹爪 · 腕部 RealSense D435 · ROS Noetic · MoveIt 1 · OctoMap

输入物体名称和期望落点，程序从同一帧 RGB-D 锁定目标，求解三指接触位姿，检查整个抓放过程，再由所选后端进行预演或执行。底盘保持静止。默认入口只运行合成场景的运动学预演，不连接 ROS 或硬件。

[快速运行](#快速运行) · [真实模型](#真实模型) · [ROS 部署](#ros-部署) · [验证结果](#验证结果) · [比赛记录](#比赛阶段记录) · [代码与基线](docs/integration.md)

![左图为两个角度下实测的三指闭合轴，右图为独立 OctoMap 试验的原路径与绕行路径](docs/results/comparison.svg)

左图取自真实 GraspNet 网络处理合成深度后的两次 MuJoCo 仿真，箭头指向单指侧。右图来自另一次独立 OctoMap 几何回归，虚线穿过新障碍。两项试验均未驱动机械臂。[生成图表](docs/render_results.py) · [原始结果](docs/results/)

## 快速运行

从包根目录开始。推荐 Python 3.12，仿真无需权重、相机、ROS 或显示窗口。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-sim.txt
python scripts/arm_task.py
python scripts/arm_task.py --mode simulate --angle 45 --place 0.37 0.22 0 --out runs/box.json
```

Windows PowerShell 下将激活命令换为 `.\.venv\Scripts\Activate.ps1`，也可直接使用 `.\.venv\Scripts\python.exe`。默认预演成功返回 `planned`，第二条任务成功返回 `simulated`。`box.json` 记录候选、淘汰原因、阶段反馈和附着变换，`box.svg` 绘制闭合方向，`box.npz` 保存仿真关节采样。将 `--angle` 改为 0，或改用 `--cylinder`，可复验旋转和对称目标。模拟夹具明确跳过目标检测。

| 入口模式 | 数据源 | 成功含义 |
| --- | --- | --- |
| `offline`，默认 | 合成深度，已知框 | MuJoCo 全程预演，不执行动作 |
| `offline --sample captures/scene.npz` | 同步实测 RGB-D、内参和 TF | `geometry_only`，检测、几何、放置区域与候选通过，未做 IK |
| `simulate` | 合成深度，几何或 GraspNet 候选 | MuJoCo 跑完抓取、附着、搬运、释放、撤离及返回的运动学检查 |
| `plan` | 专用 Noetic 规划实例、同步关节和 RGB-D/TF | 更新该实例的规划场景，预演所有阶段。禁止启用轨迹执行，不创建动作客户端 |
| `hardware` | 已核验的实际驱动与传感器 | 需多重显式启用。只有指位、运动、场景读回和落点视觉复核均成功才报告 `completed` |

## 目录与输出

- `scripts/` 包含任务、标定、采集和诊断入口。`src/robocup_grasp/` 负责感知、几何、监督、ROS 接口和仿真。
- `src/*.cpp` 与 `srv/` 是规划和占据地图服务。`config/` 保存配置模板，`launch/` 分开管理虚拟、只规划和硬件环境。
- `tests/` 包含离线断言及显式调用的 Noetic 校验程序。`docs/` 保存复现步骤和历史结果，`reference/` 保留带许可的上游片段。
- `--out` 的任务报告和标定报告使用新的 `.json` 文件名，预测原始行 `--rows` 使用新的 `.npz` 文件名。抓放任务同时保护同名图表和轨迹。重复测试请换输出名，避免覆盖采集或既有证据。

## 真实模型

安装完整依赖，按[检测模型下载与许可](docs/detection.md)和[GraspNet 文件及许可](docs/graspnet.md)准备本地资源。检测示例需要自备 `captures/bottle.jpg`。加载采用本地文件和 SHA-256 校验。模型缺失、推理失败或候选为空时停止。

```bash
python -m pip install -r requirements-graspnet.txt -r requirements-sim.txt
python scripts/detect_image.py --image captures/bottle.jpg --target 水瓶 --detector joint
python scripts/graspnet_probe.py --target banana --detector joint --rows runs/banana.npz
python scripts/arm_task.py --mode simulate --generator graspnet --config config/arm.example.yaml --angle 45 --out runs/gn45.json
PYTHONPATH=src python -m unittest discover -s tests -v
```

PowerShell 测试时先设置 `$env:PYTHONPATH="src"`，再运行 `python -m unittest discover -s tests -v`。只安装仿真依赖时会跳过部分相机和神经网络算子用例。单元测试不需要权重。上面三条推理命令另外实测模型。

| 技术路线 | 参数与判断 |
| --- | --- |
| [AprilTag](docs/apriltag.md) | `--detector apriltag --generator geometry`。实测标签尺寸和安装关系决定物体包围框，PnP 结果与深度独立核对 |
| [YOLO + 深度](docs/geometry.md) | `--detector yolo --generator geometry`。用前景点云、支撑面、主轴和三处指垫支撑生成多个候选 |
| [开放词汇及双模型](docs/detection.md) | `--detector dino` 或默认 `joint`。已知类需同帧双侧一致，开放文本需完整匹配且无重叠异类冲突。多件同类可加 `--selector leftmost`、`rightmost` 或 `151,112`。不确定时有限次重观测 |
| [GraspNet 6-DoF](docs/graspnet.md) | 真实 RGB-D 默认使用 `--generator graspnet`，标签模式默认几何。Open3D 滤波、网络推理、前景和分数筛选后转换到三指 TCP，检查两种接触面分配。所有路线共用任务、地图与规划检查 |

## 一次抓放如何完成

1. 先检查配置、模式、观察位、时钟和反馈。同步 RGB、对齐深度、内参及采集时刻的 TF，锁定目标。腕部相机采用 `T_world_ee × T_ee_camera`。统一使用米、弧度、列向量和 ROS 四元数顺序 `x,y,z,w`。
2. 分割桌面以上的主体，剔除无效深度、异常点和歧义区域。估算尺寸和物体姿态，验证落点有足够已观测的支撑与开爪空间。应用已测的 `T_ee_tcp`，反求末端目标。
3. [场景服务](docs/octomap.md)过滤机器人本体，保留侧壁、桌面和邻近障碍。目标用独立碰撞体表示。MoveIt 回读占据树，按候选预演十个阶段，淘汰无逆解、超限、碰撞、笛卡尔不完整和时间预算不足的路径。可行候选再比较稳定性、净空和关节行程。
4. 打开夹爪，到达预抓取位，重新观测并锁定同一物体。在更新的场景内从实际关节预演接近、闭合、携物、释放、撤离和待机，出口受阻时停在预抓取位。通过后才接近并闭合。三指反馈确认后，按实际末端反馈重算 `T_ee_object`，附着物体，抬升并保持姿态搬运。用 `T_world_object_goal × inv(T_ee_object)` 反求放置末端位姿。
5. 缓降至支撑面上方的小间隙，复核位置、倾斜和非对称物体长轴，确认开爪，解除附着并更新物体世界位置。重新检查撤离路径。硬件模式在撤离后还要看见物体位于预期落点，最后返回 SRDF 的 `Home`。持物失败停止并保持当前夹持状态，不自动松爪或回零。场景提交或释放状态不明时要求检查现场。

`--place X Y Z` 表示配置中固定规划系 `frame` 下的**物体底面中心**，单位 m，Z 必须等于实测 `table_z`。保持目标原有偏航，默认释放间隙 2 mm。适用于固定基座、水平支撑面和轮廓可观测的直立刚性物体。透明瓶、异形瓶、遮挡、堆叠、动态障碍和未知空间仍有风险。规划检查只覆盖已建模静态环境。

## ROS 部署

使用独立 Ubuntu 20.04 / Noetic 工作区，准备 MoveIt 1、OMPL、TRAC-IK、OctoMap、cv_bridge、RealSense ROS 1、与[版本说明](DEPENDENCIES.md)匹配的完整 Kinova ROS 源码和厂商 API。`reference/` 是保留署名的摘录，不是完整驱动。将本包放在 `src/robocup_grasp`，将完整 Kinova 源树放在 `src/kinova-ros`。以下命令在专用工作区根目录执行。先在已准备好的系统上检查依赖，不要覆盖现有驱动。

```bash
source /opt/ros/noetic/setup.bash
chmod +x src/robocup_grasp/scripts/*.py
rosdep check --from-paths src --ignore-src
catkin_make --only-pkg-with-deps robocup_grasp kinova_msgs kinova_description j2s7s300_moveit_config
source devel/setup.bash
python3 -m venv --system-site-packages .venv-noetic
source .venv-noetic/bin/activate
cd src/robocup_grasp
python -m pip install -r requirements-graspnet.txt
python tests/check_noetic.py
cp -n config/arm.example.yaml config/arm.local.yaml
```

保留 Noetic 的 Python 3.8 及生成消息搜索路径。每个新终端重新加载 ROS 和工作区，运行视觉脚本时激活对应虚拟环境。各命令中的相对模型路径均以包根目录为准。仅做无硬件的 MoveIt 碰撞探针，请按[固定起点与终点验收](docs/octomap.md#moveit-只规划复测)启动虚拟关节源。

### 相机、话题与标定

- 按[只读采集说明](docs/capture.md)核对 `/camera/color/image_raw`、`/camera/color/camera_info`、`/camera/aligned_depth_to_color/image_raw` 和 `/j2s7s300_driver/out/joint_state`。D435 ROS 1 驱动对齐示例为 `roslaunch realsense2_camera rs_camera.launch align_depth:=true`。核对消息头、单位、畸变、分辨率和设备时间。
- [示例配置](config/arm.example.yaml)中 `null` 需要现场测量。核实模型规划系、`j2s7s300_end_effector`、彩色光学系和动态腕部 TF。采集 25 组姿态，解算并独立核验 `T_ee_camera`。将实测外参发布到单一 TF 树，若驱动已发布相机内部 TF，须换算到其父链，避免光学系多父节点。
- 测量 `T_ee_tcp`、桌面边界与厚度、夹爪可用宽度、三指指位曲线和观察位，核对腕部相机、支架和线缆的碰撞几何。模板不会自动认可标定。缺少这些数据时，真实观测模式会在执行前报出缺项。

### 识别水瓶并规划到指定位置

先准备独立主站下的同步关节、相机与 TF 数据源。可以回放匹配的录包，保证图像时间前后的 TF 覆盖、同一时钟和唯一关节状态发布源。无有效数据则任务停止。两个终端分别执行以下命令。例中桌面高度为 0，落点为 (0.37, 0.22, 0) m，实际使用前按测量替换。

```bash
roslaunch robocup_grasp plan_only.launch joint_states:=/j2s7s300_driver/out/joint_state
```

```bash
python scripts/arm_task.py --mode plan --config config/arm.local.yaml --target 水瓶 --detector joint --generator graspnet --place 0.37 0.22 0 --out runs/bottle-plan.json
```

`plan` 会向专用 MoveIt 实例写规划场景，不会向电机发命令。若使用 `/joint_states`，启动参数和配置必须同步修改。`max_age` 应同时匹配采集与地图服务。超时应核对计算延迟和数据流，不可重写采集时间。只做文件回放可换为 `--mode offline --sample captures/scene.npz`，无需 ROS。

### 真机启动与停止，仅供后续现场验收

**本版本未经过真机验收。** 硬件入口默认关闭。先在独立副本按[驱动补丁、构建与检查](docs/driver.md)完成驱动验证，勿替换共享系统库。需有现场授权、独立停机手段、受控工作区和人员监护。先做无电机联调、专用规划实例验收和最低风险分段测试。不得在虚拟主站、仿真时钟或 ROS 录包环境中启用真机。

1. 退出仅规划实例。确认真机为 J2S7S300 与非 v1 三指，处于实测静止观察位，手中无物且已开爪。核对实机 URDF、相机 TF 与周围净空。硬件驱动启动本身可能影响设备状态。仅在现场准许后，使用独立终端依次启动已验证的驱动、D435 与控制器。`hardware_moveit.launch` 复用驱动加载的模型，不启动底盘、导航或任务。
2. 确认实际控制器、完整关节反馈、保护心跳和专用场景正常。检查 `/execute_trajectory`、`/j2s7s300_driver/fingers_action/finger_positions`、`/robocup_grasp/update_map` 和 `/robocup_grasp/plan_stage`。在本机配置中核实 `max_tracking_error`，独立确认后才将 `calibration_verified` 和 `hardware_enabled` 设为真。
3. 原驱动的三指末节关节反馈在 `kinova_arm.cpp` 中填零，不能当作独立末节测量。须核实实际弯曲时的碰撞包络、关节联动和夹持反馈曲线。以下为分别在不同终端运行的现场命令。最后一行能够发出真实动作，须最后单独启动。不要整段批量运行。

```bash
roslaunch kinova_bringup kinova_robot.launch kinova_robotType:=j2s7s300
roslaunch realsense2_camera rs_camera.launch align_depth:=true
roslaunch robocup_grasp hardware_moveit.launch start_controllers:=true
```

```bash
python scripts/arm_task.py --mode hardware --enable-real-motion --config config/arm.local.yaml --target 水瓶 --detector joint --generator graspnet --place 0.37 0.22 0 --out runs/bottle-hardware.json
```

4. 正常取消用任务终端 Ctrl+C，查看退出状态、`payload`、`attached`、`error`、`stop_error` 和 `scene_requires_inspection`。异常时优先遵循现场停机规程。软件取消和心跳不能证明已物理停止。确认静止并妥善处理载荷后，再按现场顺序关闭控制器、相机和驱动，恢复 `hardware_enabled: false`。指位受阻可由卡滞造成，不能单独证明持物。

## 验证结果

| 当前版本项目 | 结果与证据 |
| --- | --- |
| 构建 | Python wheel、独立 OctoMap 可执行文件、Noetic 两个服务节点及补丁驱动交叉编译链接通过。[构建范围](docs/octomap.md#编译与接口验证记录) |
| 离线 | Python 3.12 和 3.8 各通过 71 项历史回归。公开版将一项未授权分发的照片测试换成透视变形 JPEG 角点测试。覆盖无效深度、缺失或过期 TF、歧义、路径不完整、抓空、携物故障、释放和落点异常。25 组[合成标签图](docs/results/handeye-synthetic.json)平移 RMSE 0.4594 mm，最大旋转误差 0.1036° |
| 真实模型 | 原始截图中水瓶联合 IoU 0.9702。[YOLO](docs/results/yolo.json) · [DINO](docs/results/dino.json) · [联合](docs/results/joint.json) · [文本](docs/results/red-cap.json) · [无目标](docs/results/zebra.json) · [单侧拒绝](docs/results/single.json)。独立 [RGB-D 样例](docs/results/graspnet-banana.json) 344 → 35 → 12，止于相机系 |
| 运动学仿真 | [长方体 0°](docs/results/yaw0.json)、[45°](docs/results/yaw45.json)、[更换落点](docs/results/second.json)和[圆柱](docs/results/cylinder.json)完成抓放。另用真实网络运行[两个角度](docs/graspnet.md)。[70 mm 通道](docs/simulation.md)空爪可过，携物受阻 |
| 独立 OctoMap | 合成深度加入障碍后，[原路径](docs/results/scan_baseline.csv)碰撞，[绕行路径](docs/results/scan_detour.csv)横移 80 mm，固定起终点。使用真实占据树和简化扫掠盒 |
| ROS 软件在环 | Ubuntu 20.04 的 Noetic 客体完成两节点 catkin 编译、消息往返和 CTest。虚拟 JACO2 禁用轨迹执行，[合成点云](docs/results/virtual-moveit.json) 生成 702 个占据叶，原路线索引 63 处碰撞，重新规划后 259 个采样点复检通过 |
| 待验证 | 实测 D435 与腕部 TF、实机工具包络、整段十阶段 MoveIt 抓放、真实驱动停止和实物夹持。虚拟避障探针只验证一条关节路线 |

### 比赛阶段记录

RoboCup 中国赛全国一等奖为团队成绩。下表记录比赛阶段的实物实验，与本仓库的软件验证分开统计。

| 实验 | 历史结果 |
| --- | --- |
| 眼在手标定一致性 | 25 组位姿，平移 RMSE ≤ 2 mm，旋转误差 ≤ 0.5° |
| 典型场景 GraspNet 候选 | Open3D 点云预处理及 ROI、得分过滤后 355 → 52，缩减 85.4% |
| AprilTag 辅助真机抓取 | 10 种几何物体，24/25，成功率 96%，平均定位误差 ≤ 3 mm |
| 单物体 GraspNet 自主抓取 | 单独验证 18/20，成功率 90% |

比赛阶段以 D435 点云构建 OctoMap 并接入 MoveIt 规划场景。缺少原始同批标定对、匹配 RGB-D/TF、逐次试验日志和完整比赛应用，当前工程无法据此重算上述历史指标。原归档与当前版本代码的对应关系和固定角处理见[接入记录](docs/integration.md)。

## 常见问题

- 设备配置被拒绝时，先检查是否仍有 `null`、误用布尔值、规划系与相机光学系同名，或三指反馈曲线随物宽增大而上升。不得通过关闭校验来启动。
- 缺少 `robocup_grasp.srv` 时，先构建工作区，再加载 `devel/setup.bash`。若 Kinova 配置找不到抓放能力，核对 `moveit_ros_manipulation`。
- `updated route blocked` 表示复测后下游阶段已不可行。检查日志中的阶段、目标、地图和落点，清理现场后重新观测。若已有载荷，遵守现场停止流程。

## 发布边界

保留 [Kinova 原作者与 BSD 许可](reference/kinova-ros/LICENSE)。第三方程序和模型各有适用条款。代码包不含模型权重、GraspNet 上游源码、现场配置与采集文件。本仓库供公开展示，未为原创代码授予开源许可。团队照片和实验视频不公开分发。
