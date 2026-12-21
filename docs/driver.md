# J2S7S300 轨迹控制器补丁

离线、MuJoCo 和仅规划模式均不需要这个补丁。真机入口需要核验驱动端的保护标志和新鲜心跳。仅在专用的 Kinova 源码副本上评估 [kinova-trajectory-guard.patch](../patches/kinova-trajectory-guard.patch)。本次没有修改原驱动、运行 ROS 驱动节点或接入硬件。

## 适用版本

本地源树记录的 [Kinova ROS noetic-devel 基线](https://github.com/Kinovarobotics/kinova-ros/tree/924781d3dfe241b2b94b3c72a804b80d3658cf02) 为 `924781d3dfe241b2b94b3c72a804b80d3658cf02`。原作者 Kinova Robotics inc.，沿用 [BSD-3-Clause 声明](../reference/kinova-ros/LICENSE)。保留上游仓库的 LICENSE。下表为实际用来制作补丁的两个原始文件的 SHA-256，按 LF 字节计算。

| kinova-ros 内相对路径 | SHA-256 |
| --- | --- |
| `kinova_driver/include/kinova_driver/kinova_joint_trajectory_controller.h` | `5625a1940198e0e8dcca087ff7eedcde099d20f123c2a7c44a171defc991596b` |
| `kinova_driver/src/kinova_joint_trajectory_controller.cpp` | `9b3736df67e40e1cba739d044af7b7f5cbfdbbed242b5b0ed3e18a9011404bd3` |

只支持 `robot_type=j2s7s300`、`robot_name=j2s7s300` 的专用驱动构建。该版本在型号或名称不匹配时拒绝初始化控制器。其他机械臂与多机配置请继续使用各自的原工作区。

## 离线检查与构建

在本项目根目录开始，预先准备独立的 Noetic catkin 工作区和相符的 Kinova 副本。以下示例假定本项目和 kinova-ros 位于同一 `src/` 下。命令只处理独立副本，无节点启动命令。

```bash
PATCH_FILE="$PWD/patches/kinova-trajectory-guard.patch"
cd ../kinova-ros
git rev-parse HEAD
git status --short -- kinova_driver
sha256sum kinova_driver/include/kinova_driver/kinova_joint_trajectory_controller.h \
          kinova_driver/src/kinova_joint_trajectory_controller.cpp
git apply --check --whitespace=error "$PATCH_FILE"
```

如存在本地修改、文件哈希不符或检查失败，保留那份源树，另用匹配版本复核差异。确认副本匹配后再继续。

```bash
git apply --whitespace=error "$PATCH_FILE"
g++ -std=c++11 -Wall -Wextra -Werror -Ikinova_driver/include \
    kinova_driver/test/trajectory_guard_test.cpp -o /tmp/kinova-trajectory-test
/tmp/kinova-trajectory-test
cd ../..
source /opt/ros/noetic/setup.bash
catkin_make --only-pkg-with-deps kinova_driver
```

上述 catkin 构建需要原生 ROS、相应消息包和 Kinova API。若专用工作区还需构建其他包，恢复正常构建时清除 catkin 的包白名单设置。不要在共享系统里替换其他驱动的库。

本次[交叉编译与链接](octomap.md#编译与接口验证记录)使用的补丁 SHA-256 为 `7f02063aaf4e04aa26d8096d9ac15ede5fec05c7ae87d803cec8fd098edd240a`。可用 `sha256sum "$PATCH_FILE"` 核对。生成的 ELF 仅用于构建验证，未在 Linux 上启动，也未加载设备通信库。

## 修改理由与检查项

1. 上游 `joint_trajectory_action_server.cpp` 在取消和看门狗超时时发布空轨迹。原回调可能读取 `points[0]`，也会直接索引空速度向量。补丁先结束旧速度流。收到空轨迹立即返回，收到无效轨迹拒绝接收。终止活动轨迹时显式发布七轴零速度。
2. 要求七个关节名称按驱动顺序排列，每个采样位置、速度各七项，提供加速度时也须有七项，所有数值有限。首点相对时间为零，后续严格递增，末速度接近零。速度限值采用该项目 [joint_limits.yaml](../reference/kinova-ros/kinova_moveit/robot_configs/j2s7s300_moveit_config/config/joint_limits.yaml) 中的 0.35 rad/s。
3. 原代码在日志表达式内执行索引自增。补丁改为基于单调时钟的时间查找，在两个样本间线性插值给定速度。到达终点后清除队列并发布零速度。一个周期 10 ms 的墙钟定时器在无轨迹时保持空闲。取消、替换、定时回调共享互斥锁，析构时先停止订阅和定时器再清理状态。
4. 驱动先初始化反馈数组再启动读取线程。线程每次读取后发布未锁存的 `std_msgs/Header`，预期频率约 10 Hz。默认私有标志为 `/j2s7s300_driver/trajectory_guard_enabled`，心跳为 `/j2s7s300_driver/trajectory_guard`，`frame_id` 为 `j2s7s300`。进程异常退出后参数可能残留。检查时间戳、数据来源和当前二进制，禁止手工设置标志绕过检查。
5. 七轴角速度反馈沿用上游 `kinova_arm.cpp` 的 `convertKinDeg` 规则。`getJointVelocities` 已做固件倍率补偿，读数大于 180 时先减 360，再换算为 rad/s。例如 359.9 表示 −0.1°/s，约 −0.001745 rad/s，满足上游动作服务器默认的 0.01 rad/s 停止速度容差。旧实现直接换算成约 6.28 rad/s，可能在终点误报失败。任一轴角速度非有限时跳过该帧控制器反馈和心跳。

## 从碰撞检查到速度命令

- [规划服务](../src/plan_stage.cpp) 对关节路径逐段插值。每个非零段至少分两段，按 MoveIt 的 arm 关节组距离计算，步距不超过 0.006 rad。服务逐点检查整机碰撞和关节范围，携物时额外检查附着状态与倾角，再用同一组采样点做迭代抛物线时间参数化。这样，即使原路径只有两个静止端点，中间仍有可用于生成速度的路点。
- [轨迹校验](../src/robocup_grasp/kinova.py) 按驱动的线性速度插值规则，对相邻速度做梯形积分。对每轴，从起点累加到每个路点所得角度与计划角度之差不得超过 0.005 rad。存在位移却全程速度接近零的轴也会被拒绝。该检查评估理想命令的积分误差，实际跟踪仍需关节反馈。
- [任务调度](../src/robocup_grasp/task.py) 在候选预演时累计各段已知的手臂轨迹时长，选定后复核全程预算。每次执行前用当前重规划时长加上后续预演时长，与任务和静态场景的剩余时间比较。任一时限不足就拒绝下发。夹爪动作、感知、规划和通信耗时未计入轨迹时长，运行中仍须监测超时。

## 真机联锁和反馈

- 在 `arm.local.yaml` 中填写实测的 `max_tracking_error`，以弧度表示所有关节允许的最大跟踪误差。默认值为空，仅硬件模式需要。硬件自检要求大于 0 且不超过 0.05 rad。先在受控条件下按时间戳比较计划与反馈，检查通信延迟、驱动跟踪能力和实际障碍净空，再确定适用值。如果达不到所需精度，停止并复核控制器。
- 硬件入口在连接动作客户端之前、预演转执行时以及每个动作之前核对设备型号、非 v1 手指、实时时钟、MoveIt 执行权限和补丁。关节状态与心跳必须来自默认驱动节点。按 ROS 时间戳和单调时钟到达时间双重检查，任一超过 0.5 s 即拒绝该样本。
- `/move_group/moveit_controller_manager` 必须为 `moveit_simple_controller_manager/MoveItSimpleControllerManager`。`/move_group/controller_list` 中须有且仅有一个 `FollowJointTrajectory` 控制器，名称为 `j2s7s300`，`default` 为真，`action_ns` 为 `follow_joint_trajectory`，关节顺序为 `j2s7s300_joint_1` 至 `j2s7s300_joint_7`。手臂经 `/execute_trajectory` 交给 MoveIt，夹爪单独使用 `/j2s7s300_driver/fingers_action/finger_positions`。这项检查可拦截误配的虚拟控制器，现场仍需核对动作服务器与实际驱动连接。
- 夹爪反馈以编码器单位计。驱动的 `/j2s7s300_driver/fingers_action/tolerance` 未设置时，使用目标版本的源码默认值 64。要求 `min_resistance < contact_overtravel`，且 `contact_overtravel + finger_tolerance` 小于驱动成功容差。三个手指的连续测量均须稳定，夹持时还须符合开度标定曲线及最小受阻量。指位证据无法区分所有误夹或卡滞情形。
- [任务端](../src/robocup_grasp/ros_backend.py) 检查路点时间、角度、速度、平均段速度与末速度。运动中按反馈时间戳插值计划位置，检查跟踪误差与指位。开合夹爪时也检查手臂是否移动。动作成功后须取得三个新样本，检查手臂是否稳定、终点是否一致以及夹爪状态。
- [动作客户端](../src/robocup_grasp/kinova.py) 使用单调时钟限制等待。监控失败时只取消当前目标，最多等 1 s 确认终态。任务失败后再以新关节反馈复核静止状态。发生超时、数据中断或未确认停止时检查结果中的 `error` 与 `stop_error`，不执行自动回零或松爪。

在本项目根目录执行 `PYTHONPATH=src python -m unittest discover -s tests -p test_driver.py -v`，可复现联锁、时间与轨迹校验、动作失败、取消和超时的离线测试。该测试使用内存记录器，未建立 ROS 连接。

## 实测范围及剩余风险

- 对上游两个文件的临时副本完成 `git apply --check --whitespace=error`、实际应用后逐文件比对、反向检查。补丁内的独立 C++11 测试通过，覆盖时间插值、空队列、非有限值、顺序、缺失速度、超速和终点。反馈测试覆盖七轴顺序、正负小速度、180 与 360 边界、停止速度容差、NaN 和无穷大。
- 另用记录器替代 ROS 发布器，编译测试修改后的取消、定时和清理方法。正常结束、取消、非法轨迹替换、并发取消与定时回调均通过。该测试只覆盖本地回调逻辑。
- 独立副本已针对 Ubuntu Focal / ROS Noetic 交叉编译、链接。gencpp 和 genaction 生成 73 个 Kinova 头文件，Clang 18.1.6 以 C++11 编译 14 个源文件。LLD 链接 `libkinova_driver.so`（`-z defs`）、`kinova_arm_driver`、`joint_trajectory_action_server`、`gripper_command_action_server`、`kinova_tf_updater` 和 `kinova_interactive_control`。objdump 确认 ELF64 x86-64，nm 确认库包含 `clearTrajectory` 和 `feedbackRadians`。构建中出现了 Boost 弃用警告和上游 `kinova_interactive_control.cpp` 的条件赋值警告。尚未验证原生 catkin、ROS 回调队列、厂商 USB / Ethernet API 和物理急停，也没有启动这些节点。
- 仍是基于给定速度的开环输出，接受后立即计时，不处理预约启动。两点之间的实际位置取决于采样、延迟与控制器响应。发布零速度、动作取消回执和保护心跳都不能证明机械臂已停止。断电、通信中断、进程崩溃、驱动卡死或其他发布者干扰都可能导致停机命令未送达。
- 启用硬件前，在不连接电机的试验环境核验轨迹跟踪、停止、命令替换、驱动失联与时间异常。确认独立的现场停机手段有效。出现停止未确认时停止后续任务，保持物体状态并由现场人员处置。夹爪原驱动遇到堵转或取消时可能重启 API 并返回失败，不得把失败回执当作夹持成功。
