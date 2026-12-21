# AprilTag 与眼在手标定

[检测模块](../src/robocup_grasp/apriltag.py)有两种用途。标定时观察固定在工作台上的标签，计算腕部相机到末端的变换。任务执行时识别与物体刚性连接的标签，按实测安装关系投影物体包围盒，再与对齐深度交叉验证。两种场景可使用不同标签。标定程序仅读取本地文件，不控制机械臂。

## 先明确测量量

- 矩阵均为 4×4 齐次刚体变换，采用米和列向量。`T_parent_child` 把 child 系点坐标转换到 parent 系。`camera` 表示彩色光学系，X 向右、Y 向下、Z 向前。`ee` 是任务使用的末端链节，须与采样 TF 一致。
- 支持 `tag16h5`、`tag25h9`、`tag36h10` 和 `tag36h11`。确认实际打印的 family、ID 和标签黑色外框边长 `tag_size`。测量打印成品，排除外侧白边。正看印刷面时，标签原点在中心，X 沿标记正向向右、Y 向上、Z 朝外。检测角点从标记左上起顺时针排列。参见 [OpenCV 标签角点定义](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html) 和 [IPPE 正方形角点顺序及手眼 API](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)。
- 使用当前分辨率的相机内参、去畸变的 RGB 和同一几何下的对齐深度，保持相机安装固定。检查相机与机械臂时间源。标签平整、清晰且四角可见。检测使用 OpenCV 的 AprilTag 字典、亚像素角点和 IPPE 双解，再用 LM 优化。排除背向、负深度、重投影 RMSE 超限的结果。若两个解的像素误差相差不足 0.25 px 但姿态相差超过 3°，本帧拒绝。一个画面内相同 ID 重复出现时也拒绝。

## 离线求解手眼变换

在受控现场按实验室规程采集至少 25 个不同且已静止的腕部姿态，绕至少两个不平行的轴改变方向。标签在世界系内必须固定，不能跟随机械臂运动。每帧保存采集时刻的末端 TF，禁止用最新 TF 代替。将数组用 `numpy.savez_compressed` 写入 `captures/handeye.npz`，不使用 pickle。

| 数组 | 格式与含义 |
| --- | --- |
| `T_world_ee` | N×4×4，末端到世界或固定基座参考系，所有样本统一 |
| `stamp`、`tf_stamp` | 长度 N 的图像与 TF 时间戳，秒，正值且严格递增，默认最多相差 0.025 s |
| `rgb`、`K` | 路径 A。N×H×W×3 的 uint8 RGB 与 3×3 或 N×3×3 内参 |
| `family`、`id`、`tag_size` | 路径 A。Unicode 字符串、整数、米，均为标量 |
| `T_camera_tag` | 路径 B。已核验的 N×4×4 标签到相机变换。与 `rgb` 互斥 |
| `T_world_tag_reference` | 可选。独立测得的 4×4 固定标签到同一世界系的变换 |

从工程根目录执行，需先按[视觉环境说明](detection.md)安装依赖。标签路线本身无需下载 YOLO 或 DINO 权重。

```bash
python scripts/calibrate_handeye.py --samples captures/handeye.npz --out config/handeye.local.json
```

OpenCV Park 求解 `T_ee_camera`，逐帧回算 `T_world_ee @ T_ee_camera @ T_camera_tag`。结果 JSON 中的平移误差为每帧中心到基准的欧氏距离，旋转误差为对应旋转矩阵之间的最小转角。基准优先使用独立测量值；未提供时使用样本位置均值和投影到 SO(3) 的旋转均值。后一种情况只能说明同一组样本的闭环一致性。程序不删除超差帧，并分别报告逐帧值、RMSE、最大值。**平移 RMSE ≤ 2 mm 且最大旋转误差 ≤ 0.5°** 时 `passed` 为真。退出码 0 表示过线，2 表示超差，1 表示输入无效或求解失败。失败时不要沿用之前生成的报告。

即便过线，仍应在未参与拟合的姿态上独立复核，检查工具偏置及相机安装稳定性。将核实后的 `T_ee_camera` 录入本地 `arm.local.yaml`，同时维护 TF 发布源。程序不会替你声明标定已通过或自动启用硬件。

## 物体标签路线

填写[设备配置](../config/arm.example.yaml)的 `apriltag` 段。除 family、id、tag_size 外，`target` 指定该 ID 所绑定的物体名称，`tag_T_object` 是物体中心坐标系到标签坐标系的实测变换，`object_size` 是物体局部 X、Y、Z 三方向包围尺寸，单位米。物体直立时局部 Z 沿高度。默认 `max_reprojection_px` 为 1.5 px。标签方向或安装位置变化后必须重测。

任务参数选 `--detector apriltag --generator geometry`，提供与配置匹配的 `--target`。程序计算 `T_camera_object = T_camera_tag @ tag_T_object`，投影八个顶点得到物体框。按[几何模块](geometry.md)提取前景并独立估计物体中心与尺寸。标签与深度的中心差超过 5 mm、水平两边排序后任一边或单独高度差超过 8 mm、朝上轴差超过 8°，或非对称物体长轴差超过 8° 时拒绝。标签框、标签姿态或单点深度都不能直接下发给机械臂。

## 可重复的回归

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_apriltag.py -v
mkdir -p runs
PYTHONPATH=src:tests python -c "import numpy as np, test_apriltag as t; np.savez_compressed('runs/synthetic_handeye.npz', **t.image_fixture())"
python scripts/calibrate_handeye.py --samples runs/synthetic_handeye.npz --out runs/synthetic_handeye.json
```

历史对照使用自有实拍图。公开测试改用 OpenCV 生成透视变形、JPEG 压缩的 ID 0 标记，逐角和中心误差必须在 2 像素内。其余测试使用下表中的合成变换和图像。

| 输入 | 实测结果 | 范围 |
| --- | --- | --- |
| 历史纸盒照片（原图未公开） | tag36h11，ID 0，四角均值约 (920.69, 372.95) px | 二维识别。未据此推定现场参数、标签尺寸或手眼变换 |
| 25 组已知刚体变换 | 恢复的 `T_ee_camera` 与设定真值逐项相差小于 1e−8 | 合成数据，验证变换方向及求解 |
| 25 张透视渲染的标签图像与腕部姿态 | Python 3.13 下平移 RMSE 0.4594 mm，最大 0.5845 mm；旋转 RMSE 0.0646°，最大 0.1036° | 合成数据，包含角点、PnP、手眼求解并对照已知标签世界位姿 |
| 合成标签和独立光线平面求交深度 | 中心偏差小于 2 mm，可生成候选。给标签估计注入 10 mm 偏移后拒绝 | 标签与深度交叉验证 |

还检查了不同步、姿态不足、重复 ID、无标签及错误外部基准。上述数值没有使用历史真机标定样本，不能代表真实平台误差。
