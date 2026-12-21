# OctoMap 接入与避障验收

本地已用真实 OctoMap 库验证合成深度点云对路径判定的影响，并交叉编译和链接了两个 ROS 节点。MoveIt 运行时的避障结果仍需在 Noetic 环境按下文复测。当前方案适用于受控静态场景，没有实现运动中的实时动态避障。

## 从深度帧到规划场景

1. [ROS 观测端](../src/robocup_grasp/ros_scene.py) 对齐 RGB、深度和内参，按图像时间查询 TF。反投影后的 XYZ 和相机光心都位于实际规划坐标系，单位 m。必须核对 MoveIt 的规划系与设备配置。J2S7S300 的独立 URDF 中 `world` 和 `root` 之间有固定关节。
2. [场景预处理](../src/robocup_grasp/validation.py) 只扣除选中物体的前景掩膜。桌面由实测边界和厚度构成的实体盒 `robocup_support` 表示。为免桌面体素侵入物体底部，抓取和放置足迹外扩 12 mm 内只略去高度落入标定桌面带的桌面点。保留其他桌面点、侧壁及邻物。目标单独建模为 `robocup_target`。高度与桌面误差带相近的薄片有漏检风险。
3. [建图服务](../src/scene_octomap.cpp) 接收 [UpdateMap](../srv/UpdateMap.srv)，服务名为 `/robocup_grasp/update_map`。请求包含小端 FLOAT32 XYZ 点云和相机光心。点云必须有有效时间戳、正确的规划系且时间递增。匹配最近的完整关节状态，要求与帧时间差不超过 100 ms，并逐关节对照 MoveIt 当前状态，差值超过 0.015 rad 时拒绝。依据当时的 URDF 碰撞几何去除机械臂本体。相机、支架和线缆须在部署用模型中另行核实。
4. [建图核心](../src/occupancy.hpp) 去除非有限值、量程外的点和孤立回波。一个体素内至少两次返回，或 26 邻域内至少还有一个有回波的体素，才作为有效端点。用相机光心作射线原点，在已有树的副本上调用 `insertPointCloud`。新障碍命中会立即覆盖积累的空闲证据。原有障碍由后续观测的空闲射线逐步消退，视野外的占据仍保留。没有调用全图清空服务。
5. 通过 `/get_planning_scene` 读取场景，确认原有地图的类型、坐标、原点及分辨率兼容，提交前再次核对地图未被其他写入者改动。通过 `/apply_planning_scene` 以差量形式提交非空完整树，再从 MoveIt 回读，逐项核对地图位姿、格式、分辨率和序列化内容。[MoveIt 1 的场景实现](https://github.com/moveit/moveit/blob/noetic-devel/moveit_core/planning_scene/src/planning_scene.cpp) 会重新序列化树，观测时间以服务确认的 `stamp` 为准。拒绝错误、过期或回读不一致的结果。若写入后回读失败，应先检查当前场景再重试。
6. [分段规划服务](../src/plan_stage.cpp) 从 MoveIt 克隆完整场景，在同一份地图内检查逆解、各阶段运动和手中物体。预演闭合仅在私有场景允许三处指端接触目标。实际夹持确认后按末端与物体的相对变换附着，松开确认后更新世界物体。任务检查场景摘要及首帧时效，变化或超时则停止。

## 配置与限制

Kinova 的 `sensor_manager.launch.xml` 设置了 25 mm 分辨率和 5 m 最大量程，配套的 `j2s7s300_moveit_sensor_manager.launch.xml` 为空。请使用本项目的独立入口，确保同一规划实例中只有一个地图写入者。请勿同时启用未扣除目标的深度插件。原版 `move_group_j2s7s300.launch` 的关节话题默认值指向另一型号，本项目显式指定关节源。

| 参数 | 默认值 | 核对内容 |
| --- | --- | --- |
| `~joint_states` | 独立探针和仅规划使用 `/joint_states` | 必须与 MoveIt 使用同一完整关节源，包括指关节 |
| `~resolution` | 0.005 m | 与 `/move_group/octomap_resolution` 及已有场景一致 |
| `~max_range` | 2.0 m | 从光心计算欧氏距离。深度 Z 量程和欧氏距离分别生效 |
| `~max_age` | 探针 5 s，任务启动文件 6 s | 包含推理、建图和回读耗时。另有任务级 `scene_ttl` |
| `~self_padding` | 0.008 m | 根据模型与实测误差复核，过大会吞掉紧邻机械臂的障碍 |
| `~min_points` | 100 | 过滤后独立端点体素数 |

未观测区域不能视为已验证安全。玻璃、反光、细线、遮挡和稀疏点云都可能漏检。旧目标曾作为环境障碍时，保留的体素可能阻挡新任务。场景改变后应重新获取覆盖工作区的观测，在专用静态规划实例中复验，禁止通过忽略碰撞或擦掉周边体素强行通过。

## 独立 OctoMap 回归

在包根目录、已安装 CMake、C++14 编译器及 OctoMap 开发库的环境执行。Ubuntu 上相应开发包为 `liboctomap-dev`，也可使用 [OctoMap 上游源码](https://github.com/OctoMap/octomap/tree/007a0b5b6e4d3bb6c54f2c65a12234e03adcd72f) 构建并配置 `octomap_DIR`。

```bash
cmake -S . -B build/octomap -DOCTOMAP_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/octomap --target octomap_probe
(cd build/octomap && ctest --output-on-failure)
mkdir -p runs
./build/octomap/octomap_probe runs/scan_
```

[测试程序](../tests/octomap_probe.cpp) 使用合成针孔相机、5 mm 体素、固定高度和平移包围盒。检测整段线段与扩张后的占据叶是否相交，在有限横移范围内搜索绕行。最后一个命令先保存 `runs/scan_baseline.csv`，加入障碍后再保存 `runs/scan_detour.csv`。本地以 MSYS2 GCC 15.2 和 OctoMap v1.10.0 实测结果如下。

| 测项 | 结果 |
| --- | --- |
| 同一空桌连续 7 帧 | 13,520 个占据叶，起点 (−0.18, 0, 0.15) 到终点 (0.18, 0, 0.15) 的直线可通行 |
| 原路径加入一帧障碍 | 13,828 个占据叶，旧路径碰撞。新路径经 (−0.18, −0.08, 0.15) 和 (0.18, −0.08, 0.15) 绕行，起终点不变 |
| 再输入局部视场及空帧 | 视野外障碍保留，空帧被拒，旧路径仍碰撞 |
| 100 mm 通道 | 宽 40 mm 的空爪包围盒可通过，宽 130 mm 的携物包围盒受阻 |

这些数字仅覆盖占据树和上述几何检查。七轴运动学及完整抓放另见 [MuJoCo 仿真](simulation.md)。

## MoveIt 只规划复测

使用独立的 ROS Noetic 主站，不连接真机或驱动。确认工作区包含此包、完整 `kinova_description` 和 `j2s7s300_moveit_config`，安装 MoveIt 1、OMPL、TRAC-IK、OctoMap 和关节状态发布器。以下命令从 catkin 工作区根目录执行。

```bash
source /opt/ros/noetic/setup.bash
catkin_make --only-pkg-with-deps robocup_grasp
source devel/setup.bash
roslaunch robocup_grasp probe_moveit.launch
```

在同工作区的第二个终端执行。输出目录须为新目录，避免覆盖历史证据。

```bash
source devel/setup.bash
rosparam get /move_group/allow_trajectory_execution
rosrun robocup_grasp probe_moveit.py --goal Home --synthetic --out runs/moveit-01
```

[探针启动器](../launch/probe_moveit.launch) 只启动虚拟关节状态、机器人状态、禁用执行的 MoveIt、分段规划及地图服务。[探针脚本](../scripts/probe_moveit.py) 要求执行参数为 `false`，使用当前虚拟关节状态和 SRDF 的目标，保存 `baseline.json`。用 FK 选择远离两端的掌部路径位置，生成一片带时戳的合成障碍点云并请求建图。若使用同步录包，可将 `--synthetic` 换为 `--cloud-topic "$CLOUD_TOPIC" --origin "$CX" "$CY" "$CZ"`，提供规划系 XYZ32 点云及该帧相机光心。录包和节点必须共用时钟，避免双重关节源。

判定要求起点与终点依然有效，旧路径按单轴最大 0.02 rad 步长插值后，`/check_state_validity` 必须返回与 `<octomap>` 的接触。重新提交相同规划请求。若成功则保存经复检的 `detour.json`，若求解失败或超时则在 `result.json` 记录相应错误码。超时仅说明本次未找到路径。无地图接触、端点阻塞或其他错误均不能算验收通过。结束后在启动终端按 Ctrl+C 关闭专用实例。

## 编译与接口验证记录

- 在 Windows 隔离目录解包 Ubuntu Focal 和 ROS Noetic 开发包，核对软件包索引摘要。以 `gencpp` 0.7.2 生成两个服务的 C++ 头。用 Clang 18.1.6、C++14 和 LLD 18.1.6 交叉编译、动态链接 `scene_octomap` 与 `plan_stage`，目标为 Linux x86-64。头文件及链接库来自 MoveIt 1.1.16、roscpp 1.17.4、OctoMap 1.9.8、Eigen 3.3.7 和 Boost 1.71。用 `objdump -p` 确认 ELF64 格式和直接动态库依赖。
- 以 Noetic `genpy` 生成 Python 服务类型，核对两份服务的类型摘要与 C++ 一致。用 ROS 消息类完成建图及分段规划各自请求和响应、运动规划请求、有效性请求、FK 请求及场景请求共 8 项序列化往返。使用合成的两个关节路点检查探针插值，得到 159 个样本。
- 另用 [check_noetic.py](../tests/check_noetic.py) 核验生成服务、附着体位姿和 0.5 mm 底部内缩、世界物体及地图摘要。仅修改时间戳时场景摘要不变，改变占据数据时摘要改变。Windows 测试使用真实 genpy 类型和 tf.transformations，未加载的 cv_bridge、tf2_ros 原生接口由内存对象替代。Linux 构建后可直接执行 `python tests/check_noetic.py`。
- 上述交叉编译与下述原生互通测试分开记录。驱动的独立验证见[控制器补丁](driver.md)。

## 虚拟 JACO2 联调

在无网卡的 Ubuntu 20.04.5 客体使用 ROS Noetic、MoveIt 1.1.16、OMPL、TRAC-IK 及 Kinova J2S7S300 原模型。GCC 9.3 与 catkin 完成两个节点和消息编译，`ctest --output-on-failure` 通过。`python3 tests/check_noetic.py` 在原生 ROS 消息、TF 与 cv_bridge 环境中通过。

软件模拟的 CPU 在默认 5 秒内未完成地图事务，原生服务拒绝过期输入。只在合成障碍的虚拟实例中使用 `roslaunch robocup_grasp probe_moveit.launch max_age:=60.0`。此参数不会改变任务启动文件或设备配置。使用交叉链接节点、相同 ROS 共享库与上文 Home 探针，获得[服务返回的数据](results/virtual-moveit.json)。139 个原始插值样本中的第 63 号样本与地图碰撞，涉及第七连杆和第一指。重规划成功且 259 个样本通过。OMPL 每次结果可能变化，判据是接触、端点有效和新路径无碰撞。

联调时先安装 `moveit_ros_manipulation`，该插件由 Kinova 启动文件请求。额外的 `python3 tests/check_planning_services.py` 从包根目录运行，只连接刚完成合成建图的虚拟实例。测试在远离工作区处临时加入支撑体，检查超速请求、夹爪私有预演、错误点云和原地图保持，结束后移除测试支撑体。请勿连接使用实际设备的 ROS 主站。常规部署使用 catkin 编译；手动通过 LLD 链接 Linux 异常处理代码时必须保留异常展开信息及索引，否则拒绝错误请求时进程可能退出。
