# 七自由度 Kinova JACO2 机械臂的 RGB-D 自主抓取

[English](README.md) · [视觉模型](docs/inference.md) · [手眼标定与坐标](docs/geometry.md) · [Noetic 虚拟规划](docs/noetic.md)

**2025 RoboCup 中国赛家庭组全国一等奖 · 机械臂控制负责人**

我在 10 人赛队的 3 人技术组中负责机械臂控制，在 ROS Noetic 下集成 JACO2、三指夹爪和腕部 RealSense D435，完成眼在手标定、TF 统一与抓取流程。感知从 AprilTag 定位逐步扩展到 YOLO 结合深度定位，再到 GraspNet 六自由度位姿估计。D435 点云经 OctoMap 接入 MoveIt 规划场景。

![MuJoCo 虚拟机械臂绕过障碍物完成抓放，右图同步显示物体底面高度](docs/transfer.gif)

上图由仿真关节采样与正运动学计算生成。手腕到接触垫的连线只用于示意。直接转移时，物体会与 170 mm 高的隔板碰撞。规划器额外抬升约 45 mm，复核带载转移的 108 个采样姿态，最终放置并回位。这里验证的是离散碰撞与运动学接触。刚性附着模型无法预测夹持力或滑移。

## 快速运行

从仓库根目录开始，使用 Python 3.12。Windows PowerShell 下将激活环境的命令换成 `.\.venv\Scripts\Activate.ps1`。也可以直接运行 `.\.venv\Scripts\python.exe`。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/arm_task.py --mode simulate --detector apriltag --angle 45 --obstacle .385 .11 .085 .2 .026 .17 --out runs/wall.json
python tests/run_offline.py
```

此入口通过生成的彩色图像识别 AprilTag，用对齐深度估计几何，自动选择抓取方向。障碍物参数依次为中心坐标和三个方向的完整尺寸，单位为米。程序先预演全程，接近前再次核对目标和接触关系。`wall.json` 应显示 `simulated` 与 `released`。同名 SVG 展示闭合方向，NPZ 保存十阶段关节路径。重复运行请使用新文件名。

## 模型与仿真

安装独立的模型环境并自行取得外部资源后，可按[模型说明](docs/inference.md)运行以下命令。

```sh
python scripts/graspnet_probe.py --source external/graspnet-baseline --checkpoint models/checkpoint-rs.tar --models models --detector dino --target "cracker box" --simulate-box 0.34 -0.15 --out runs/box.json --rows runs/box.npz
```

在 GraspNet 公开示例帧中，Grounding DINO 定位纸盒，Open3D 清洗点云，GraspNet 解码 344 个候选。其中 127 个在检测区域内，74 个达到得分阈值，25 个落在实测顶面上。三指筛选达到 8 个候选的上限。程序以支撑平面建立虚拟坐标系，将估计的单个纸盒置于空桌面，利用同一批网络候选完成 MuJoCo 抓放。示例没有真实机械臂外参，第二次观察来自虚拟场景，原图杂物未参与碰撞计算。

同一示例上的香蕉测试使用 YOLOv8s 和 Grounding DINO 同帧匹配，得到 344 → 35 → 12 个相机系候选。生成的 45° 标签盒测试采用真实 GraspNet 权重，筛出 4 个三指姿态，在有、无隔板两种场景中均完成十阶段仿真。

## 实验记录和适用范围

| 比赛阶段实验 | 历史结果 |
| --- | --- |
| 25 组手眼标定位姿一致性 | 平移 RMSE ≤ 2 mm，旋转误差 ≤ 0.5° |
| 典型场景 Open3D 预处理、ROI 与得分过滤 | 355 → 52，缩减 85.4% |
| 10 种几何物体的 AprilTag 辅助真机抓取 | 24/25，成功率 96%，平均定位误差 ≤ 3 mm |
| 单独进行的单物体 GraspNet 自主抓取 | 18/20，成功率 90% |

上述结果来自原项目的不同实验。当前公开代码可独立开展合成标定、录制样本推理、虚拟规划与运动学仿真。25 组生成的手眼标定图像针对已知参考值测得平移 RMSE 0.464 mm、最大旋转残差 0.103°，仅用于回归测试。

[虚拟 MoveIt 实验](docs/noetic.md)通过深度图构造点云，验证原路径与 OctoMap 发生碰撞，再检查绕行路径。该测试关闭轨迹执行。真实部署还需复核相机与工具外参、夹爪反馈曲线、关节跟踪、现场防护和独立停机措施。[设备配置模板](config/arm.example.yaml)默认禁止硬件执行。

[第三方说明](THIRD_PARTY_NOTICES.md)列出上游依赖、授权与使用限制。仓库未附带模型权重、训练集、队内原始影像或厂商 SDK，项目整体暂未授予开源许可。

## 技术文档

| 环节 | 阅读入口 |
| --- | --- |
| 系统与感知 | [接口与调用链](docs/integration.md) · [只读采集](docs/capture.md) · [AprilTag 与手眼标定](docs/apriltag.md) |
| 目标与姿态 | [同帧检测](docs/detection.md) · [GraspNet 三指适配](docs/graspnet.md) |
| 规划与控制 | [OctoMap 与 MoveIt](docs/octomap.md) · [MuJoCo 仿真](docs/simulation.md) · [驱动保护与反馈](docs/driver.md) |
| 构建与来源 | [运行依赖](DEPENDENCIES.md) · [第三方授权与引用](THIRD_PARTY_NOTICES.md) |
