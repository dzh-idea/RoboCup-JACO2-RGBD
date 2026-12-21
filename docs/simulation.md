# J2S7S300 运动学仿真与携物检查

[simulator.py](../src/robocup_grasp/simulator.py) 在内存中生成 MuJoCo 模型。关节原点、固定轴 RPY、局部旋转轴和末端固定变换取自 Kinova 的 `kinova_description/urdf/j2s7s300.xacro`。原代码声明见 [Kinova BSD 许可](../reference/kinova-ros/LICENSE)。初始关节角及返回目标取自项目 [SRDF 的 Home 状态](../reference/kinova-ros/kinova_moveit/robot_configs/j2s7s300_moveit_config/config/j2s7s300.srdf)。

## 模型与验证范围

- 关节 2、4、6 的范围分别为 47° 至 313°、30° 至 330°、65° 至 295°。其他四轴按 xacro 的 continuous 类型处理。使用 MuJoCo 前向运动学与雅可比，通过带阻尼的差分逆运动学求解各目标。没有真实电机或控制器参与。
- 连杆用胶囊体近似。简化三指使用一侧一个、对侧两个平动指垫，双指间距 24 mm，最大净开口 110 mm。这些尺寸只描述测试夹具。模型没有复现指节联动、腕部相机外壳、连接线、摩擦、惯量和滑脱。
- 预抓取和回 Home 采用关节插值，每步最大角变化 0.015 rad。接近、抬升、搬运、下降和撤离进行笛卡尔插值，每步平移不超过 3 mm。出现逆解失败、关节跳变或碰撞时拒绝整段。离散采样可能漏掉间隔内的接触。
- MuJoCo 查询每个样本的碰撞，净空输出封顶 40 mm。允许物体在起落时接触桌面，闭合和持物阶段只允许三个指垫与目标接触。闭合与松开各检查 45 个开度样本。闭合时三处表面距离均须在 ±0.5 mm 内。
- 持物时每步按 `T_world_ee @ T_ee_object` 更新包围盒或圆柱，松爪后把物体留在放置点。仿真不积分动力学，2 mm 释放间隙到支撑面的落稳过程由几何约束表示。仿真不检验真实抓力、视觉识别、MoveIt 或 OctoMap。

## 复现

以下命令在包根目录执行。使用独立环境安装 NumPy、SciPy、MuJoCo。本地验证使用 MuJoCo 4.2.0、SciPy 1.18.1。

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_simulator.py -v
python scripts/arm_task.py --mode simulate --place 0.37 0.22 0 --out runs/first.json
python scripts/arm_task.py --mode simulate --place 0.29 -0.16 0 --out runs/second.json
python scripts/arm_task.py --mode simulate --cylinder --place 0.37 0.22 0 --out runs/round.json
```

Windows PowerShell 下运行单元测试前设置 `$env:PYTHONPATH = "src"`，再执行 `python -m unittest discover -s tests -p test_simulator.py -v`。确认输出没有跳过 MuJoCo 用例。报告中的 `events` 记录夹持、附着、开爪、解除附着、撤离和返回。对应的 NPZ 存放各阶段的七轴采样位置，单位 rad，无时间参数，不能发送到设备。

## 本地复测记录

合成相机提供 480 × 400 对齐深度与真实值检测框，物体初始中心为 (0.40, 0, 0.04) m。表中放置点为世界系下物体底面中心。四组均完成附着、搬运、释放、解除附着、撤离和返回 Home。

| 测试物 | 目标落点，m | 解除附着后的中心，m | 搬运段样本数 |
| --- | --- | --- | --- |
| 长方体，0° | (0.37, 0.22, 0) | (0.37, 0.22, 0.04) | 76 |
| 长方体，45° | (0.37, 0.22, 0) | (0.37, 0.22, 0.04) | 76 |
| 长方体，0° | (0.29, −0.16, 0) | (0.29, −0.16, 0.04) | 66 |
| 圆柱 | (0.37, 0.22, 0) | (0.37, 0.22, 0.04) | 76 |

### 同一条轨迹，空手与携物

[test_same_path_empty_passes_loaded_fails](../tests/test_simulator.py) 先保存第一组搬运轨迹，再在两侧加入各 10 × 60 × 70 mm 的长方体。两者中心位于 (0.345, 0.11, 0.175) m 和 (0.425, 0.11, 0.175) m，通道宽 70 mm。测试先断言新旧场景生成的全部 76 个关节样本一致，再检查两种状态。

| 载荷 | 实测结果 |
| --- | --- |
| 空手，夹爪打开，目标留在原桌面 | 全部样本通过，最小净空约 5.67 mm |
| 夹持沿通道宽度方向约 91 mm 的长方体 | 搬运段被拒绝，报 `collision obstacle_0 / target`，首次报告的穿入约 2.54 mm |

障碍物通过测试夹具直接加入 MuJoCo，未经过深度传感器或占据地图。该测试单独验证携物体积的影响。另有用例检查开合中途的指尖碰撞、放下后目标阻挡撤离、抓空、关节超限和无逆解。
