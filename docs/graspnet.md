# GraspNet 六自由度位姿与三指适配

[网络适配器](../src/robocup_grasp/graspnet_adapter.py)加载本地基线的训练权重，复用其 GraspNet 和 pred_decode。输入相机系点云，输出带得分的位姿。模型给出的平行夹爪抓取需要进一步转换为 JACO2 的三指接触，才能进入运动规划。

## 文件和复现环境

1. 阅读 [SJTU 非商业研究许可](https://github.com/graspnet/graspnet-baseline/blob/280c215129f759ed8649cb4e89fc5dfee55f4f80/LICENSE)。在适用许可下，准备受信任的 [graspnet-baseline 源码及权重](https://github.com/graspnet/graspnet-baseline/tree/280c215129f759ed8649cb4e89fc5dfee55f4f80)。测试的源码基线为 `280c215129f759ed8649cb4e89fc5dfee55f4f80`。保持 `models/`、`utils/`、`pointnet2/`、`knn/` 及 `doc/example_data/` 的原目录结构。把完整源码目录放在 `external/graspnet-baseline/`。
2. 从该版本 README 的预训练模型部分获取 RealSense 权重 `checkpoint-rs.tar`，直接放入 `models/`，无需解包。本次使用的文件 SHA-256 为 `60680087c61cba2b6791614fef1519071e294f6dcaf99b3f581bb95f7c51a868`，模型记录 epoch 18。配置核验散列，加载时使用 `weights_only=True` 和严格参数匹配。不要信任不明来源的 Python 仓库或检查点。外部源码、样本和权重均不随工程分发。
3. 在独立的 Python 3.12 环境安装依赖，按[双模型说明](detection.md)准备 YOLOv8s 和 Grounding DINO tiny。以下命令均从包根目录执行。若已有源码和模型，用探针参数 `--source`、`--checkpoint` 或任务入口参数 `--graspnet-source`、`--graspnet-checkpoint` 分别指定。修改这两个路径不会绕过校验。

```bash
python -m pip install -r requirements-graspnet.txt -r requirements-sim.txt
python scripts/graspnet_probe.py --target banana --detector joint --rows runs/banana.npz
python scripts/arm_task.py --mode simulate --generator graspnet --config config/arm.example.yaml --angle 0 --out runs/gn0.json
python scripts/arm_task.py --mode simulate --generator graspnet --config config/arm.example.yaml --angle 45 --out runs/gn45.json
```

CPU 路径使用[本项目的推理算子](../src/robocup_grasp/pointops.py)实现最远点采样、球邻域、柱邻域、索引及插值。仅在导入外部模型时临时提供兼容模块，结束后恢复模块搜索路径。CPU 路径无需编译上游 CUDA 扩展。没有训练、梯度或 CUDA 等价性验证。选择 CUDA 前需要按上游说明在对应 PyTorch 环境另行构建扩展。测试版本会在上游 `torch.cross` 调用处产生弃用提示，当前固定环境能完成推理。

## 真实 RGB-D 样例

[本次探针输出](results/graspnet-banana.json)来自上游 `doc/example_data` 的彩色图、深度图、工作区掩膜及 `meta.mat`。读取相机内参与 `factor_depth`，按光轴深度反投影。彩色图中两个模型一致选中唯一的 banana，YOLO 0.8623、DINO 0.8250，IoU 0.9853。

| 数据处理 | 计数 |
| --- | ---: |
| 非零深度与工作区掩膜 | 513,688 |
| Open3D 3 mm 体素降采样 | 74,787 |
| 20 邻域、2 倍标准差滤波 | 74,775 |
| 固定随机种子 7，网络采样 | 20,000 |
| 网络解码 | 344 |
| 正深度种子投影落在联合框及工作区掩膜内 | 35 |
| 抓取得分 ≥ 0.20 | 12 |

测试用 Windows Python 3.12、NumPy 1.26.4、PyTorch 2.7.1、SciPy 1.14.1、Open3D 0.19.0。浮点计算、点云遍历顺序和运行库会影响数量。输出 NPZ 的 `decoded`、`roi_score` 保存筛选前后 N×17 行。列依次为得分、宽度、高度、深度、按行展开的 3×3 旋转、相机系 XYZ 和物体 ID。样例缺少与本机机械臂配套的 TF，探针在相机系停止。框内还可能有背景。12 个候选没有经过现场三指接触确认、IK 或 MoveIt 规划。

另用 Windows Python 3.8.10、PyTorch 2.4.1、NumPy 1.24.4、SciPy 1.10.1、Open3D 0.18.0 运行[相同探针](results/graspnet-banana38.json)。两份 NPZ 中 `decoded` 和 `roi_score` 数值逐项相同。该环境另用 MuJoCo 3.2.3 跑通 45° 运动学仿真。没有使用 ROS 节点或实物设备。

## 任务中的约束

- 真实任务先用深度分割锁定物体，在中心附近保留环境上下文输入网络。网络种子投影须落在该物体的实际前景掩膜。建图仍用全幅场景，避免裁走周围障碍。
- 夹爪局部 X 指向物体，Y 沿开合，Z 为其余正交方向。把种子用采集时刻的 `T_world_camera` 转换到规划系，沿网络接近轴移动预测深度，以 [Y,Z,X] 作为三指 TCP 的初始轴。拒绝接近轴与负支撑面法线夹角大于 25° 的提案。
- 仅把接近物体侧面法线的闭合轴对正到实测轮廓轴，允许角差不超过 15°。圆柱沿原建议的水平投影。保持接近方向在闭合轴正交平面内的倾角。沿闭合轴将夹持中心校正到中面，偏移不得超过两个体素或物宽的六分之一，两者取小。保留其余位置分量。以补偿像素间距后的外形宽度检查开度、双指间距、指尖桌面净空以及三处材料支撑。
- 单指和双指各自换面也要检查。按末端空间距离与旋转去重，默认最多 8 个候选，再用实测 `T_ee_tcp` 反求末端目标。完整预演通过后，按得分、净空和关节变化选优。全部失败会报告拒绝原因，不改用其他生成器。抓取前硬件模式再检测并核验同一接触位姿。

## 真实网络与合成深度联测

这两次由同一合成器提供已知框和对齐深度，跳过 RGB 检测。使用真实 GraspNet 权重、Open3D 与 MuJoCo 运动学，完成从预演、夹持到释放及返回。下表为完整 [0°](results/gn0.json) 和 [45°](results/gn45.json) 日志的摘要。

| 物体偏航 | 解码 → 前景 → 得分 → 三指提案 | 选中闭合轴 XY | 末端目标 XYZ，m |
| --- | --- | --- | --- |
| 0° | 29 → 24 → 18 → 6 | (0, 1) | (0.4252, 0, 0.0700) |
| 45° | 21 → 18 → 15 → 4 | (0.7071, −0.7071) | (0.3987, −0.0013, 0.0702) |

三指提案数包含双向枚举、去重和截断。`rejected` 的计数覆盖实际检查过的分支，不能把各项直接相减。末端高度和长轴方向的偏移随预测而变化。姿态矩阵及选中索引见 JSON，[候选方向图](results/gn45.svg)可查看逐项评分。运动学边界见[仿真说明](simulation.md)。
