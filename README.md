# 基于 Atlas 200I DK A2 的 YOLOv10 模型部署与验证

> 单类行人物体检测 · Ultralytics YOLOv10s · PyTorch / ONNX / OM

本项目把 YOLOv10s 单类行人（`person`）检测模型部署到华为昇腾 Atlas 200I DK A2 开发板。板端使用 C++ 和 AscendCL（ACL）完成异步推理，OpenCV V4L2 摄像头采集与预处理，FFmpeg H.264 编码，并通过 MediaMTX 发布 RTSP 实时视频流。

## 仓库内容

```text
.
├── main.cpp                  # 板端 C++ ACL 推理、摄像头采集、检测框绘制和 RTSP 推流
├── CMakeLists.txt            # OpenCV + AscendCL 编译配置
├── best.pt                   # YOLOv10s 训练权重
├── best.onnx                 # 导出的 ONNX 模型
├── best.om                   # Atlas 200I DK A2 使用的离线 OM 模型
├── .gitattributes
├── .gitignore
└── README.md
```

## 模型

ONNX/PT 权重元数据显示本模型为 **Ultralytics YOLOv10s**，训练配置为单类 `person`（`data/data.yaml`）。

| 文件 | 大小 | 用途 |
| --- | ---: | --- |
| `best.pt` | 16,544,449 字节（约 15.8 MiB） | PyTorch 训练权重 |
| `best.onnx` | 29,132,385 字节（约 27.8 MiB） | ONNX 中间模型，用于验证或 ATC 转换 |
| `best.om` | 18,133,595 字节（约 17.3 MiB） | Ascend 离线模型，板端直接加载 |

SHA256：

```text
best.pt
ab45d9a28ea0edd1bc0b8c9c799beddcfb0f9c3c948b1dec97b06c7d515d8fcb

best.onnx
304aabb5ead5835c7753a30cdd8ac2345c44dd3335a82f460204c856ee823d60

best.om
4f30fb763310e08589c6abc2eea8e95372add051f7ed924207aab5b2bfb0b5c0
```

模型输入为 `1×3×640×640` 的 RGB 张量（像素归一化到 `[0,1]`，NCHW 排列）。YOLOv10 的端到端输出为 `[1,300,6]`，每个候选目标的 6 个值是：

```text
x1, y1, x2, y2, confidence, class_id
```

坐标为相对 640×640 输入图像的位置。当前模型只有 `person` 一个类别。

## 板端处理流程

```text
V4L2 摄像头 (/dev/video0)
        │  BGR 原始帧
        ▼
Resize 640×640 → BGR 转 RGB → 除以 255 → NCHW float
        │
        ▼
aclrtMemcpyAsync（Host → Device）
        │
        ▼
aclmdlExecuteAsync（NPU 推理）
        │
        ▼
aclrtMemcpyAsync（Device → Host）→ 解析 300 个候选框
        │
        ▼
置信度过滤 (0.25) → NMS (IoU 0.45) → 坐标映射和绘制
        │
        ▼
FFmpeg H.264 / RTSP → MediaMTX → VLC 播放
```

板端程序的主要参数位于 `main.cpp` 头部：

```cpp
constexpr int kDeviceId = 0;
constexpr int kModelW = 640;
constexpr int kModelH = 640;
constexpr float kConfThresh = 0.25f;
const char* kModelPath = "/root/cann-yolo26-atlas-main/best.om";
const int kCameraId = 0;
const std::string kRtspUrl = "rtsp://localhost:8554/detect_result";
```

> **模型路径注意**：`main.cpp` 中的 `kModelPath` 写的是 `/root/cann-yolo26-atlas-main/best.om`。仓库根目录的 `best.om` 对应这个路径。运行前请把仓库放到 `/root/cann-yolo26-atlas-main`，或把 `kModelPath` 改成实际路径。

## 环境要求

- 华为昇腾 Atlas 200I DK A2 开发板
- CANN / AscendCL，默认路径 `/usr/local/Ascend/ascend-toolkit/latest`
- OpenCV（板端 C++ 工程）
- FFmpeg（含 `libx264`）
- CMake ≥ 3.10、支持 C++17 的编译器
- V4L2 摄像头，默认设备 `/dev/video0`
- MediaMTX RTSP 服务器（用于接收 FFmpeg 推流）
- 可选：YOLOv10 训练环境为 Python 3.9、PyTorch 2.0.1（仅训练和导出模型时需要）

## 板端编译与运行

### 1. 准备 MediaMTX 和 FFmpeg

```bash
cd /root
wget https://github.com/bluenviron/mediamtx/releases/download/v1.11.3/mediamtx_v1.11.3_linux_arm64v8.tar.gz
tar -xzvf mediamtx_v1.11.3_linux_arm64v8.tar.gz

# 安装 FFmpeg（按需使用 sudo）
apt install -y ffmpeg
```

### 2. 启动 RTSP 服务

```bash
cd /root
./mediamtx &
```

### 3. 编译推理程序

将本仓库放到 `/root/cann-yolo26-atlas-main`，然后执行：

```bash
cd /root/cann-yolo26-atlas-main
source /usr/local/Ascend/ascend-toolkit/set_env.sh

mkdir -p build && cd build
cmake ..
make -j$(nproc)
./yolo26_acl_demo
```

可执行文件名 `yolo26_acl_demo` 沿用了原工程的构建目标名；实际加载的是本仓库中的 YOLOv10 `best.om`。

### 4. PC 端拉流

在局域网 PC 上用 VLC 打开网络串流：

```text
rtsp://<板端IP>:8554/detect_result
```

板端默认监听/推流目标端口为 `8554`，流路径为 `/detect_result`。

## 模型转换（参考）

仓库已包含 `best.pt`、`best.onnx` 和 `best.om`，通常不需要重新转换。需要复现转换流程时，可参考以下步骤。

### PyTorch → ONNX

```bash
yolo export model=best.pt format=onnx imgsz=640 opset=13 simplify=True
```

### ONNX → OM（ATC）

```bash
atc --model=best.onnx --framework=5 --output=best \
    --input_format=NCHW --input_shape="images:1,3,640,640" \
    --soc_version=Ascend310 --log=info --out_nodes="output:0"
```

> 上述 ATC 参数来自原实验报告。不同 CANN 版本/板端环境对 `--soc_version` 的要求可能不同（Atlas 200I DK A2 部分环境使用 `Ascend310B4`），重新转换时请以板端实际 CANN 工具链和芯片要求为准。

## 已知限制与说明

- 模型是单类 `person` 检测器；`main.cpp` 的类别表也只配置了 `person`。如果替换为多类别模型，需要同步补充类别名称和输出解析。
- YOLOv10 端到端模型本身不依赖 NMS，但当前 `main.cpp` 仍调用 `cv::dnn::NMSBoxes` 做 IoU 0.45 的去重；保留该步骤不会改变单类模型的基本输出，但会额外消耗 CPU。
- `main.cpp` 中的模型路径以 `cann-yolo26-atlas-main` 命名，而仓库/模板目录名是 `cann-yolo-atlas-main`（YOLOv10 目录）；运行前需按上面的说明统一路径。
- 本次上传未在本机重新使用 CANN/ATC 编译或上板测试，模型文件来自原项目。
- 仓库未包含训练数据、训练脚本、带个人信息的实验报告和演示视频；原工程中的 `build/` 编译产物、目标文件和 `desktop.ini` 也已排除。板端运行步骤已整理在本 README 中。
- `best.onnx` 元数据带有 `AGPL-3.0 License (https://ultralytics.com/license)` 声明。模型由 Ultralytics YOLOv10s 训练/导出，再发布或对外提供服务时请遵守 Ultralytics 的许可要求。
- 原实验报告中提到的预训练权重为 `yolov8m.pt`，但模型文件元数据明确显示为 **YOLOv10s**；本仓库以实际模型文件为准。
