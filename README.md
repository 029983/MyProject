# 交通监控智能分析系统

基于计算机视觉的交通路口智能监控系统，实时分析交通监控视频，检测目标物体、红绿灯状态、车流量、人流量和违规行为。

## 功能特性

- **目标检测**：基于YOLOv3实时检测行人、车辆、摩托车等目标
- **红绿灯识别**：通过HSV颜色空间识别红绿灯状态（红灯/绿灯）
- **流量统计**：实时统计行人数量、车辆数量和摩托车数量
- **违规检测**：检测行人闯红灯行为，标记违规人员
- **视频统计分析**：离线视频分析，统计总人流量和车流量
- **实时监控**：Web界面实时显示视频流和统计数据
- **视频控制**：支持暂停、继续、调速、跳转等播放控制

## 项目结构

```
jsjsjzy/
├── scripts_2/              # 核心视频分析模块
│   ├── video_demo.py       # 视频分析主逻辑（目标检测、红绿灯识别、流量统计）
│   ├── darknet.py          # YOLOv3网络定义
│   ├── util.py             # 工具函数（NMS、类别加载、图像预处理）
│   ├── bbox.py             # 边界框处理
│   ├── detect.py           # 颜色检测（红绿灯、车辆颜色）、违规检测
│   └── preprocess.py       # 图像预处理（letterbox缩放）
├── web_frontend/           # Web前端界面
│   ├── app.py              # Flask后端服务（API路由、视频处理、实时广播）
│   ├── templates/
│   │   ├── index.html      # 主界面（实时视频监控）
│   │   └── stats.html      # 统计分析页面
│   └── requirements.txt    # Web依赖
├── videos/                 # 测试视频
│   ├── traffic.flv
│   └── traffic_2.flv
├── yolov3/                 # YOLOv3模型
│   ├── cfg/                # 配置文件
│   ├── data/               # 类别数据
│   └── weights/            # 预训练权重
├── requirements.txt        # 项目依赖
└── README.md               # 项目说明
```

## 核心模块

### 视频分析模块 (`scripts_2/video_demo.py`)

**主要函数**：

- `target_detect(model, frame)`：YOLOv3目标检测，返回检测结果、标注图像和违规人数
- `traffic_light_detect(output, img)`：识别红绿灯状态（red/green/unknown）
- `classNum_detect(output)`：统计各类别目标数量（people, cars, motors）

### YOLO网络模块 (`scripts_2/darknet.py`)

实现YOLOv3深度学习网络结构，支持：
- 从配置文件加载网络结构
- 前向传播获取检测结果
- 加载预训练权重

### 工具函数模块 (`scripts_2/util.py`)

提供NMS（非极大值抑制）、类别加载、图像预处理等功能。

### 颜色与违规检测模块 (`scripts_2/detect.py`)

- `traffic_color_detect(img)`：检测红绿灯颜色
- `detect_people_if_violation(position)`：检测行人是否在人行道违规区域
- `get_motor_poisition(outputs)`：获取摩托车位置，用于避免误判
- `detect_people_with_motor(people_center_x, motors_center)`：检测行人与摩托车重叠

### Web后端模块 (`web_frontend/app.py`)

提供RESTful API接口，支持：
- 模型加载与状态查询
- 视频上传、播放、控制
- 实时数据获取
- 统计分析功能

## 技术栈

- **深度学习框架**：PyTorch
- **目标检测**：YOLOv3 (Darknet-53)
- **图像处理**：OpenCV
- **Web框架**：Flask
- **前端**：HTML5, CSS3, JavaScript

## 安装与运行

### 环境要求

- Python 3.7+
- CUDA 10.0+（可选，GPU加速）

### 安装依赖

```bash
pip install -r requirements.txt
```

### 下载YOLOv3权重

```bash
# 下载YOLOv3权重（约240MB）
wget https://pjreddie.com/media/files/yolov3.weights -P yolov3/weights/
```

### 运行Web版

```bash
cd web_frontend
python app.py
```

然后打开浏览器访问 `http://localhost:5000`

## API接口

### 模型管理

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/load_model` | POST | 加载YOLO模型 |
| `/api/model_status` | GET | 获取模型状态 |

### 视频控制

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/open_video` | POST | 打开视频文件 |
| `/api/close_video` | POST | 关闭视频 |
| `/api/pause_video` | POST | 暂停视频 |
| `/api/resume_video` | POST | 继续播放 |
| `/api/set_speed` | POST | 设置播放速度 |
| `/api/seek_to` | POST | 跳转到指定帧 |
| `/api/get_video_info` | GET | 获取视频信息 |

### 数据获取

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/video_feed` | GET | 获取视频帧和数据 |
| `/api/stats` | GET | 获取当前统计数据 |
| `/api/update_features` | POST | 更新功能开关 |

### 统计分析

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/upload_video` | POST | 上传视频用于统计分析 |
| `/api/start_analysis` | POST | 开始视频分析 |
| `/api/stop_analysis` | POST | 停止视频分析 |
| `/api/analysis_status` | GET | 获取分析状态 |
| `/api/analysis_frame` | GET | 获取分析帧 |
| `/api/analysis_result` | GET | 获取分析结果 |
| `/api/reset_analysis` | POST | 重置分析统计 |

## 使用说明

1. **加载模型**：启动服务后自动加载YOLO模型
2. **打开视频**：点击上传按钮选择视频文件
3. **功能选择**：勾选需要启用的检测功能
4. **查看结果**：在界面上查看实时视频流和统计数据
5. **统计分析**：切换到统计页面进行离线视频分析

## 支持的视频格式

MP4、AVI、FLV、MOV、WMV、MKV、WebM、M4V、MPEG、3GP、TS

## 性能优化

- **GPU加速**：安装CUDA和cuDNN提升推理速度
- **帧跳帧**：每隔2帧处理一次，平衡性能与实时性
- **多线程处理**：视频读取与推理并行执行

## 注意事项

1. 首次运行需要下载YOLOv3权重（约240MB）
2. 建议使用GPU加速，CPU推理速度较慢
3. 部分视频格式可能需要安装额外解码器

## 许可证

MIT License