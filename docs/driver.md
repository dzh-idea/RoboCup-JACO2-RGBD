# J2S7S300 轨迹保护与夹爪反馈

[项目入口](../README.zh-CN.md) · [离线构建与补丁检查](noetic.md) · [配置模板](../config/arm.example.yaml)

离线、仿真和仅规划模式均不要求控制器补丁。[补丁](../patches/kinova-trajectory-guard.patch)针对 Kinova 的 `noetic-devel` 版本 `924781d3dfe241b2b94b3c72a804b80d3658cf02`，只适用于型号和名称均为 `j2s7s300` 的专用构建。评估时使用独立源树，并保留[上游许可](../reference/kinova-ros/LICENSE)。

| 上游输入 | 原始文件 SHA-256，换行按 LF 计算 |
| --- | --- |
| `kinova_driver/include/kinova_driver/kinova_joint_trajectory_controller.h` | `5625a1940198e0e8dcca087ff7eedcde099d20f123c2a7c44a171defc991596b` |
| `kinova_driver/src/kinova_joint_trajectory_controller.cpp` | `9b3736df67e40e1cba739d044af7b7f5cbfdbbed242b5b0ed3e18a9011404bd3` |

## 为什么要检查速度流

该驱动按速度插值。取消或看门狗超时可能产生空轨迹。补丁先结束旧速度流，再处理空轨迹、非法输入或替换请求。活动轨迹结束时发布七轴零速度。时间查找使用单调时钟，定时周期 10 ms，取消、替换与定时回调共用互斥锁。

七个关节须按驱动顺序排列，位置、速度和提供的加速度均须有限且维度正确。首点从零时刻开始，时间严格递增，末速度接近零。驱动限值为 0.35 rad/s，任务另按 `speed_scale` 限制速度。任务端还逐段积分相邻速度的均值，若累计角度相对计划路径偏差超过 0.005 rad，则拒绝轨迹。负角速度按固件约定转换，例如 359.9 对应 −0.1°/s。

## 运行时约束

- [控制适配器](../src/robocup_grasp/kinova.py)检查驱动身份、非 v1 手指、保护标记、控制器映射、MoveIt 执行权限与时钟。`/j2s7s300_driver/trajectory_guard` 心跳和关节状态同时按消息时间与单调到达时间检查，时限为 0.5 s。遗留参数不能代替有效心跳。
- 机械臂经 MoveIt 的 `/execute_trajectory` 接口使用唯一的 `j2s7s300/follow_joint_trajectory` 控制器，夹爪使用 `/j2s7s300_driver/fingers_action/finger_positions`。两者在虚拟测试中均不发送动作。
- [三指映射](../src/robocup_grasp/validation.py)按实测 `grip_curve` 插值得到三指编码器期望值。要求 `min_resistance < contact_overtravel`，且 `contact_overtravel + finger_tolerance` 小于驱动动作容差。该版本的默认容差为 64 个编码器单位。连续反馈必须落入校准区间并满足受阻量要求。堵转、取消或失败不计为成功。
- [ROS 后端](../src/robocup_grasp/ros_backend.py)按关节采样时刻核对跟踪误差，夹爪动作期间也检查机械臂是否发生位移。监控失败后取消当前目标，再按新反馈检查静止状态。检查 `error` 和 `stop_error`，尤其是持物过程中。失败后不会自动松爪或回零。

## 验证边界

[控制回归测试](../tests/test_driver.py)用内存记录器验证输入、联锁、取消和超时。另在独立源码副本应用补丁，编译运行单独的 C++ 轨迹保护测试。这些测试无法证明实际速度跟踪、接触稳定性、通信中断后的停机或硬件急停效果。实际驱动、独立停机措施及现场安全流程须另行核验。
