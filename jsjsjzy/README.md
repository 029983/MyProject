# 交通监控智能分析系统

基于计算机视觉的交通路口智能监控系统，实时分析交通监控视频，检测目标物体、红绿灯状态、车流量、人流量和车牌识别。

## 目录结构

```
Intelligent-Traffic-Based-On-CV-version2.0/
├── scripts_2/              # 核心视频分析模块
│   ├── video_demo.py       # 视频分析主逻辑
│   ├── darknet.py          # YOLO网络定义
│   ├── util.py             # 工具函数
│   ├── bbox.py             # 边界框处理
│   ├── detect.py           # 颜色检测（红绿灯）
│   ├── preprocess.py       # 图像预处理
│   ├── plateRecognition.py # 车牌识别（EasyOCR）
│   └── simple_demo.py      # PyQt5演示程序
├── web_frontend/           # Web前端界面
│   ├── app.py              # Flask后端服务
│   ├── templates/
│   │   └── index.html      # Web界面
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

## 核心模块说明

### 1. 视频分析模块 (`scripts_2/video_demo.py`)

#### 功能概述
负责视频帧的实时分析，包括目标检测、红绿灯识别和流量统计。

#### 核心函数

##### `target_detect(frame)`
**功能**：使用YOLOv3进行目标检测

**原理**：
1. 将输入帧调整为416x416（YOLOv3输入尺寸）
2. 归一化处理（除以255）
3. 添加batch维度
4. 前向传播获取检测结果
5. 进行NMS（非极大值抑制）去除冗余框

**返回值**：检测到的目标列表，每个目标包含：
- 边界框坐标
- 置信度
- 类别ID

##### `traffic_light_detect(frame)`
**功能**：识别红绿灯状态

**原理**：
1. 截取图像中红绿灯区域（ROI）
2. 转换到HSV色彩空间
3. 使用颜色阈值检测红色和绿色区域
4. 计算红色和绿色区域的面积比例
5. 根据比例判断红绿灯状态

**返回值**：'red'（红灯）、'green'（绿灯）或'none'（未检测到）

##### `classNum_detect(output)`
**功能**：统计各类别目标数量

**原理**：
1. 遍历检测结果
2. 根据类别ID分类统计
3. 统计行人（person）、车辆（car/truck/bus）、摩托车（motorcycle/bicycle）

**返回值**：包含行人、车辆、摩托车数量的字典

### 2. YOLO网络模块 (`scripts_2/darknet.py`)

#### 功能概述
定义YOLOv3深度学习网络结构。

#### 核心组件

##### `Darknet(cfg_path)`
**类初始化**：从配置文件加载网络结构

**配置文件解析**：
- `[net]`：网络全局参数（输入尺寸、学习率等）
- `[convolutional]`：卷积层配置
- `[shortcut]`：残差连接
- `[route]`：路由层（特征图拼接）
- `[upsample]`：上采样
- `[yolo]`：检测层

##### `forward(x)`
**前向传播**：
1. 逐层执行网络计算
2. 在YOLO层进行检测
3. 收集多尺度检测结果

##### `load_weights(weights_path)`
**加载预训练权重**：
- 支持Darknet格式的权重文件
- 按顺序将权重加载到对应层

### 3. 工具函数模块 (`scripts_2/util.py`)

#### 核心功能

##### `load_classes(names_path)`
加载类别名称文件（coco.names），返回类别名称列表。

##### `preprocess_image(image, input_size)`
图像预处理：
1. 保持宽高比调整尺寸
2. 计算填充边距
3. 归一化处理

##### `write_results(output, confidence, nms_thresh)`
处理检测结果：
1. 过滤低置信度检测
2. 执行NMS
3. 返回最终检测框

### 4. 颜色检测模块 (`scripts_2/detect.py`)

#### 功能概述
用于检测图像中的颜色区域，主要用于红绿灯识别。

#### 核心函数

##### `detect_red(image)`
检测红色区域：
1. 转换到HSV空间
2. 定义红色阈值范围
3. 使用形态学操作去除噪声
4. 返回红色区域掩码

##### `detect_green(image)`
检测绿色区域（原理同上）

### 5. 车牌识别模块 (`scripts_2/plateRecognition.py`)

#### 功能概述
使用EasyOCR进行车牌识别。

#### 核心组件

##### `init_easyocr()`
初始化EasyOCR识别器：
- 加载中文和英文识别模型
- 支持GPU加速（可选）

##### `is_valid_plate(text)`
验证车牌格式：
1. 长度检查（7-8个字符）
2. 省份简称验证（京、粤、沪等）
3. 字母数字验证

##### `recognize_plate(image)`
识别车牌：
1. 使用EasyOCR识别图像中的文字
2. 过滤无效车牌
3. 按置信度排序返回

### 6. Web前端模块 (`web_frontend/app.py`)

#### 功能概述
提供Web界面和实时视频流处理服务。

#### 核心路由

##### `/` - 首页
返回Web界面

##### `/api/load_model` - 加载YOLO模型
- 加载YOLOv3配置和权重
- 初始化网络

##### `/api/open_video` - 打开视频文件
- 接收上传的视频文件
- 使用OpenCV打开视频流
- 启动处理线程

##### `/api/close_video` - 关闭视频
- 停止视频处理
- 释放资源

##### `/api/video_feed` - 获取视频帧和数据
- 返回最新的视频帧（Base64编码）
- 返回统计数据（人数、车数、红绿灯状态等）

##### `/api/toggle_module` - 切换功能模块
- 控制各个检测功能的开关

#### 实时数据结构
```python
latest_data = {
    'frame': '<base64编码的图像>',
    'people': 0,
    'cars': 0,
    'motors': 0,
    'traffic_light': 'red|green|none',
    'plate': '识别到的车牌',
    'status': '运行状态'
}
```

## 技术原理

### YOLOv3目标检测原理

#### 网络结构
YOLOv3采用Darknet-53作为骨干网络：
- 53个卷积层
- 残差连接（Residual Connection）
- 多尺度特征图融合

#### 检测机制
1. **特征提取**：通过Darknet-53提取图像特征
2. **多尺度检测**：在3个不同尺度上进行检测（13x13、26x26、52x52）
3. **锚框机制**：每个检测点预测多个锚框
4. **坐标预测**：预测相对于网格的偏移量

#### 损失函数
- 边界框回归损失（MSE）
- 置信度损失（Binary Cross Entropy）
- 类别损失（Cross Entropy）

### 红绿灯检测原理

#### 色彩空间转换
RGB → HSV：
- H（Hue）：色相，区分不同颜色
- S（Saturation）：饱和度，颜色鲜艳程度
- V（Value）：亮度

#### 阈值设定
- **红色**：H: 0-10 或 170-180，S: 43-255，V: 46-255
- **绿色**：H: 35-77，S: 43-255，V: 46-255

#### 形态学处理
- 腐蚀（Erosion）：去除小噪声
- 膨胀（Dilation）：连接断开的区域
- 轮廓检测：找到颜色区域

### 车牌识别原理（EasyOCR）

#### CRNN架构
- **卷积层**：提取图像特征
- **循环层**：处理序列信息（LSTM/GRU）
- **CTC损失**：处理不定长序列

#### 识别流程
1. 文本检测（定位车牌位置）
2. 文本识别（识别字符）
3. 后处理（验证格式）

## 安装与运行

### 环境要求
- Python 3.7+
- CUDA 10.0+（可选，GPU加速）

### 安装依赖

```bash
# 安装基础依赖
pip install -r requirements.txt

# 安装Web前端依赖
cd web_frontend
pip install -r requirements.txt
```

### 下载YOLOv3权重

```bash
# 创建权重目录（如果不存在）
mkdir -p yolov3/weights

# 下载YOLOv3权重（约240MB）
wget https://pjreddie.com/media/files/yolov3.weights -P yolov3/weights/
```

### 运行Web版

```bash
cd web_frontend
python app.py
```

然后打开浏览器访问 `http://localhost:5000`

### 运行PyQt5版

```bash
cd scripts_2
python simple_demo.py
```

## 功能模块说明

| 模块 | 功能 | 状态 |
|------|------|------|
| 目标识别 | YOLOv3实时目标检测 | ✅ 正常 |
| 红绿灯检测 | HSV颜色识别 | ✅ 正常 |
| 车流检测 | 统计车辆数量 | ✅ 正常 |
| 人流检测 | 统计行人数量 | ✅ 正常 |
| 车牌识别 | EasyOCR识别 | ✅ 正常 |

## 使用说明

### Web界面操作

1. **加载模型**：点击「加载YOLO模型」按钮
2. **打开视频**：点击「打开本地视频」选择视频文件
3. **选择功能**：勾选需要启用的检测功能
4. **查看结果**：在底部信息栏查看统计数据和识别结果

### 支持的视频格式
- MP4、AVI、FLV、MOV、WMV、MKV、WebM、M4V、MPEG、3GP、TS

### 快捷键
- 暂无

## 性能优化

### 推理加速
1. **GPU加速**：安装CUDA和cuDNN
2. **半精度推理**：使用FP16精度
3. **模型量化**：使用TensorRT优化

### 视频处理优化
1. **帧跳帧**：每隔N帧处理一次
2. **多线程处理**：视频读取与推理并行
3. **异步IO**：使用WebSocket实时传输

## 注意事项

1. **模型文件**：首次运行需要下载YOLOv3权重（约240MB）
2. **EasyOCR模型**：首次运行会自动下载语言模型（约1.5GB）
3. **性能要求**：建议使用GPU加速，CPU推理速度较慢
4. **视频格式**：部分格式可能需要安装额外解码器

## 许可证

MIT License

## 更新日志

### v2.0
- 重构代码结构
- 更换车牌识别为EasyOCR
- 添加Web前端界面
- 优化视频格式支持

### v1.0
- 初始版本
- 基于PyQt5的桌面应用
- 使用HyperLPR进行车牌识别