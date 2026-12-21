# 同帧双模型检测

从项目根目录运行以下命令。图片探针和 RGB-D 任务共用 [Detector](../src/robocup_grasp/detection.py)，图片探针不加载 ROS、深度估计、规划器或电机接口。

## 本地准备

在独立环境中安装 [视觉依赖](../requirements-vision.txt)。从 ROS Noetic 调用时使用系统同版本 Python 3.8 的虚拟环境并保留 ROS 包搜索路径。独立图片测试可用 Python 3.13。先激活目标环境，再执行以下命令。已有符合散列的模型可跳过对应下载。

```bash
python -m pip install -r requirements-vision.txt
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('Ultralytics/YOLOv8','yolov8s.pt',revision='8a9e1a55f987a77f9966c2ac3f80aa8aa37b3c1a',local_dir='models')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('IDEA-Research/grounding-dino-tiny', revision='a2bb814dd30d776dcf7e30523b00659f4f141c71', allow_patterns=['*.json','vocab.txt','model.safetensors'],local_dir='models/grounding-dino-tiny')"
```

| 资源 | 许可与来源 | SHA-256 |
| --- | --- | --- |
| `models/yolov8s.pt` | [Ultralytics YOLOv8s，AGPL-3.0](https://huggingface.co/Ultralytics/YOLOv8/blob/main/yolov8s.pt) | `268e5bb54c640c96c3510224833bc2eeacab4135c6deb41502156e39986b562d` |
| `models/grounding-dino-tiny/model.safetensors` | [IDEA Research Grounding DINO tiny，Apache-2.0](https://huggingface.co/IDEA-Research/grounding-dino-tiny/blob/main/model.safetensors) | `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3` |

DINO 目录还需同一版本的 `config.json`、`preprocessor_config.json`、`tokenizer_config.json`、`tokenizer.json`、`added_tokens.json`、`special_tokens_map.json` 和 `vocab.txt`。缺文件、空文件、权重校验失败、设备不可用或推理出错时任务报错。检测阶段只加载本地模型。Ultralytics 的 `.pt` 可包含序列化 Python 对象，只使用可信来源。任务配置中仅当已独立核实兼容的自训模型时才覆盖 `vision.yolo_sha256` 或 `vision.dino_sha256`。发布前检查第三方许可，权重与训练数据不随代码分发。

原归档的 `Yolov8_ros/yolov8_ros/launch/yolo_v8.launch` 配置了 `storingthegrocery.pt`，其 `scripts/yolo_v8.py` 以 `conf=0.1` 调用 Ultralytics，将 `xyxy` 结果发布到 `/yolov8/BoundingBoxes`。本地同目录的 `yolov8s.pt` 与上表官方文件散列一致，本次实测使用这个文件。团队自训文件没有参与测试。保留原 ROS 接口，新入口直接调用相同模型 API，以便和 DINO 使用同一张输入图像，不依赖异步到达的旧框。

## 判定规则

1. 输入为一张 RGB uint8 图和采集时刻。按[Ultralytics 输入约定](https://docs.ultralytics.com/modes/predict/)仅为 YOLO 将数组转成 BGR。DINO 接收 RGB PIL 图，按模型预处理器缩放、归一化；输出通过 [Transformers 4.46](https://huggingface.co/docs/transformers/v4.46.3/en/model_doc/grounding-dino) 或 [4.53](https://huggingface.co/docs/transformers/v4.53.3/en/model_doc/grounding-dino) 的后处理恢复原图高宽。两端都使用原图像素 `[xmin, ymin, xmax, ymax]` 和同一时间戳。
2. 一次只给一个物体短语。内置 `水瓶`、`矿泉水瓶`、`瓶子`、`water bottle` 映射为 `bottle`。DINO 收到 `bottle.`。可在 `vision.aliases` 增加“别名 → 英文规范词”映射。带属性的短语必须完整匹配模型返回文本，防止丢掉颜色等限定词。类别是否已知由当前 YOLO 权重的实际词表决定。
3. YOLO、DINO 框与 DINO 文本阈值分别为 0.35、0.35 和 0.25。原始结果按模型分列。仅在同模型同类别内按分数消除 IoU ≥ 0.85 的近重复框。两个网络的分数互不比较。
4. 单模型模式只使用指定模型。联合模式的已知类别要求两个网络给出数目一致、唯一一一匹配且 IoU ≥ 0.50 的同类框，取框边界等权平均。开放词汇仅在 DINO 完整命中且相同区域没有明显异类冲突时采纳。只命中一侧的已知类别、冲突和非唯一匹配均不锁定。
5. 默认要求唯一目标。多件同类用 `--selector leftmost`、`--selector rightmost` 或 `--selector 151,112`。水平中心差小于 2 px 或点落入多个框时拒绝。图像坐标随腕部相机移动，预抓取复核还需通过任务的三维身份一致性检查。任务按配置有限次重新观测。单张静态图片没有重拍能力，拒绝时退出码为 2，错误为 1，选中为 0。

## 真实模型验收

请自备含水瓶或纸盒的图片，按以下名称放在忽略提交的 `captures/` 目录。输入变化时检测框、分数和拒绝原因也会变化。单图探针把时间戳记为 0，含义为无采集时钟。JSON 中 `yolo`、`dino`、`selected`、`reason` 记录逐模型输出与选择依据。CLI 允许用 `--yolo-weights` 和 `--dino-model` 指向其他本地目录。

```bash
python scripts/detect_image.py --image captures/bottle.jpg --target 水瓶 --detector yolo
python scripts/detect_image.py --image captures/bottle.jpg --target 水瓶 --detector dino
python scripts/detect_image.py --image captures/bottle.jpg --target 水瓶 --detector joint
python scripts/detect_image.py --image captures/bottle.jpg --target "red cap" --detector joint
python scripts/detect_image.py --image captures/box.jpg --target "cardboard box" --detector joint
python scripts/detect_image.py --image captures/bottle.jpg --target zebra --detector joint
python scripts/detect_image.py --image captures/bottle.jpg --target bottle --detector joint --yolo-conf 0.80
```

Windows CPU，Python 3.13.9、PyTorch 2.7.1+cpu、torchvision 0.22.1、Ultralytics 8.3.160、Transformers 4.53.3、NumPy 2.2.6。以下结果取舍入值。纸盒行通过同一 `Detector.detect` 接口批量执行。各行均为本轮推理。

| 输入与模式 | YOLO | Grounding DINO | 选择依据与结果 |
| --- | --- | --- | --- |
| 水瓶，YOLO | bottle 0.5419 | 未调用 | `yolo/unique`，唯一瓶子 |
| 水瓶，DINO | 未调用 | bottle 0.7898 | `dino/unique`，唯一瓶子 |
| 水瓶，联合 | bottle 0.5419 | bottle 0.7898 | `dual_agreement/unique`，IoU 0.9702，合并框 [91.63, 47.34, 213.29, 292.83] |
| red cap，联合 | bottle 0.5419 | red cap 0.6045 | `open_vocabulary_dino/unique`，瓶盖框 [136.89, 46.67, 203.18, 94.61] |
| cardboard box，联合 | motorcycle 0.8828，误检左侧夹爪 | cardboard box 0.8370 | `open_vocabulary_dino/unique`，不重叠，选右侧纸盒 [795.02, 316.93, 1067.62, 640.64] |
| zebra，联合 | bottle 0.5419 | 无 | `target_not_found`，拒绝 |
| bottle，联合，YOLO 阈值 0.80 | 无 | bottle 0.7898 | `single_hit_known_class`，拒绝 |

水瓶联合原框分别为 [91.89, 47.65, 212.86, 290.83] 和 [91.37, 47.03, 213.73, 294.84]。另用独立 Windows Python 3.8.10、OpenCV 4.10、torch 2.4.1、torchvision 0.19.1、Transformers 4.46.3 与 Ultralytics 8.3.160 重跑联合水瓶命令，所得选择与上表一致。这项兼容性检查没有启动 ROS。

用于推理的历史水瓶截图本身带有历史检测框且瓶底被裁切。纸盒照片来自外部视角。二者均无同步深度与 TF。选中框只表示识别结果，不能据此推断抓取可行、部件可单独取下、模型精度或成功率。

在本机单次复用模型进程中，6 次 CPU 联合推理耗时 4.68 至 6.00 秒，加载约 14.6 秒。深度、场景构建及规划另计。现场需在目标设备上测量完整延迟，超出观测有效期应停止，并检查计算资源和图像链路。不要重写采集时间戳来绕过过期检查。
