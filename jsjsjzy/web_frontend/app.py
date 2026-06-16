# coding=utf-8
"""
交通监控智能分析系统 - Flask Web后端
提供Web界面和实时视频流处理
"""

import os
import sys
import base64
import io
import json
import threading
import time
from datetime import datetime

# 添加项目路径
project_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_dir)
sys.path.insert(0, os.path.join(project_dir, '..', 'scripts_2'))

from flask import Flask, render_template, Response, request, jsonify, send_from_directory
import cv2
import numpy as np

# 尝试导入视频分析模块
try:
    from video_demo import target_detect, traffic_light_detect, classNum_detect
    from darknet import Darknet
    import torch
    
    MODULES_AVAILABLE = True
except ImportError as e:
    print(f"警告: 部分模块导入失败 - {e}")
    MODULES_AVAILABLE = False

app = Flask(__name__)

# 全局变量
model = None
cap = None
is_processing = False
is_paused = False
stop_event = threading.Event()
play_speed = 1.0
features = {
    'target_detect': True,
    'traffic_light_detect': True,
    'cars_detect': True,
    'people_detect': True
}

# 统计分析相关全局变量
analysis_cap = None
is_analyzing = False
analysis_stop_event = threading.Event()
analysis_stats = {
    'total_people': 0,
    'total_cars': 0,
    'total_motors': 0,
    'analyzed_frames': 0,
    'is_complete': False
}
analysis_lock = threading.Lock()
analysis_frame = None
analysis_frame_lock = threading.Lock()

class ObjectTracker:
    def __init__(self):
        self.tracks = {}
        self.next_id = 1
        self.counted_ids = {'people': set(), 'cars': set(), 'motors': set()}
        self.max_age = 30
        self.iou_threshold = 0.3
    
    def iou(self, box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        return inter / (area1 + area2 - inter) if (area1 + area2 - inter) > 0 else 0
    
    def update(self, detections, frame):
        new_tracks = {}
        
        for i in range(len(detections)):
            x1 = int(detections[i, 1])
            y1 = int(detections[i, 2])
            x2 = int(detections[i, 3])
            y2 = int(detections[i, 4])
            cls = int(detections[i, -1])
            
            best_match = None
            best_iou = 0
            
            for track_id, track_data in self.tracks.items():
                if track_data['class'] == cls:
                    iou_val = self.iou([x1, y1, x2, y2], track_data['box'])
                    if iou_val > best_iou and iou_val > self.iou_threshold:
                        best_iou = iou_val
                        best_match = track_id
            
            if best_match is not None:
                track_id = best_match
            else:
                track_id = self.next_id
                self.next_id += 1
            
            new_tracks[track_id] = {
                'class': cls,
                'box': [x1, y1, x2, y2],
                'age': 0
            }
            
            if track_id not in self.tracks:
                if cls == 0 and track_id not in self.counted_ids['people']:
                    self.counted_ids['people'].add(track_id)
                elif cls == 2 and track_id not in self.counted_ids['cars']:
                    self.counted_ids['cars'].add(track_id)
                elif cls == 9 and track_id not in self.counted_ids['motors']:
                    self.counted_ids['motors'].add(track_id)
        
        self.tracks = new_tracks
        
        return self.get_counts()
    
    def get_counts(self):
        return {
            'people': len(self.counted_ids['people']),
            'cars': len(self.counted_ids['cars']),
            'motors': len(self.counted_ids['motors'])
        }
    
    def draw_tracks(self, frame):
        colors = {
            0: (0, 255, 0),
            2: (255, 0, 0),
            9: (0, 0, 255)
        }
        class_names = {
            0: 'person',
            2: 'car',
            9: 'motor'
        }
        
        for track_id, track_data in self.tracks.items():
            x1, y1, x2, y2 = track_data['box']
            cls = track_data['class']
            color = colors.get(cls, (255, 255, 255))
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            label = f"ID:{track_id} {class_names.get(cls, 'obj')}"
            cv2.putText(frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return frame

# WebSocket客户端列表
ws_clients = []
clients_lock = threading.Lock()

def broadcast(data):
    """广播消息到所有WebSocket客户端"""
    with clients_lock:
        for client in ws_clients[:]:
            try:
                if isinstance(data, dict):
                    client.send(json.dumps(data))
                else:
                    client.send(data)
            except:
                ws_clients.remove(client)

def add_log(message):
    """添加日志"""
    latest_data['status'] = f'{datetime.now().strftime("%H:%M:%S")} - {message}'

def broadcast_frame(frame_bytes):
    """广播视频帧到所有客户端"""
    frame_b64 = base64.b64encode(frame_bytes).decode('utf-8')
    latest_data['frame'] = frame_b64

def broadcast_stats(stats):
    """广播统计数据"""
    latest_data['people'] = stats.get('people', 0)
    latest_data['cars'] = stats.get('cars', 0)
    latest_data['motors'] = stats.get('motors', 0)
    print(f"更新统计数据: {latest_data['people']}人, {latest_data['cars']}车, {latest_data['motors']}摩托")

def broadcast_traffic_light(color):
    """广播红绿灯状态"""
    latest_data['traffic_light'] = color
    print(f"更新红绿灯状态: {color}")

def broadcast_violation(violation_info):
    """广播违规信息"""
    latest_data['violation'] = violation_info
    print(f"检测到违规: {violation_info}")

def process_video():
    """视频处理线程"""
    global cap, is_processing, is_paused, stop_event, model, features, play_speed
    
    frames = 0
    print("视频处理线程已启动")
    
    while is_processing and cap is not None:
        # 检查暂停状态
        while is_paused and is_processing:
            time.sleep(0.1)
            if stop_event.is_set():
                break
        
        if not is_processing or stop_event.is_set():
            break
        
        if not cap.isOpened():
            print("视频流已关闭")
            break
        
        ret, frame = cap.read()
        if not ret:
            print("视频读取结束")
            break

        img = frame.copy()
        
        if frames % 2 == 0:
            try:
                plate_frame = frame.copy()
                output = None
                orig_img = None

                stats = {
                    'people': 0,
                    'cars': 0,
                    'motors': 0
                }
                traffic_color = None
                plate_text = ""
                violation_info = ""

                if model is None:
                    print("警告: YOLO模型未加载，跳过目标检测")
                elif not features['target_detect']:
                    print("目标检测功能已关闭")
                else:
                    try:
                        output, orig_img, img, pedestrians_num = target_detect(model, frame)
                        
                        if pedestrians_num > 0:
                            violation_info = f"{pedestrians_num}人闯红灯"
                            broadcast_violation(violation_info)
                    except Exception as det_e:
                        print(f"目标检测出错: {det_e}")
                        img = frame.copy()
                        output = None

                    if output is not None:
                        if features['traffic_light_detect']:
                            try:
                                traffic_color = traffic_light_detect(output, orig_img)
                                if traffic_color:
                                    broadcast_traffic_light(traffic_color)
                            except Exception as tl_e:
                                print(f"红绿灯检测出错: {tl_e}")

                        if features['cars_detect'] or features['people_detect']:
                            try:
                                people, cars, motors = classNum_detect(output)
                                if features['people_detect']:
                                    stats['people'] = int(people)
                                if features['cars_detect']:
                                    stats['cars'] = int(cars)
                                    stats['motors'] = int(motors)
                                broadcast_stats(stats)
                            except Exception as stats_e:
                                print(f"统计检测出错: {stats_e}")

                ret, buffer = cv2.imencode('.jpg', img)
                if ret:
                    frame_bytes = buffer.tobytes()
                    broadcast_frame(frame_bytes)

            except Exception as e:
                print(f"处理帧时出错: {e}")
                add_log(f"处理帧时出错: {str(e)}")
                ret, buffer = cv2.imencode('.jpg', frame)
                if ret:
                    frame_bytes = buffer.tobytes()
                    broadcast_frame(frame_bytes)

        frames += 1
        sleep_time = 0.03 / play_speed
        time.sleep(sleep_time)

    is_processing = False

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/stats')
def stats_page():
    """统计页面"""
    return render_template('stats.html')

@app.route('/static/<path:filename>')
def static_files(filename):
    """静态文件"""
    return send_from_directory('static', filename)

# ==================== 统计分析API ====================

@app.route('/api/upload_video', methods=['POST'])
def api_upload_video():
    """上传视频用于统计分析"""
    global analysis_cap, analysis_stats
    
    if 'video' not in request.files:
        return jsonify({'success': False, 'error': '没有文件'}), 400
    
    video_file = request.files['video']
    
    if video_file.filename == '':
        return jsonify({'success': False, 'error': '文件名为空'}), 400
    
    # 保存临时视频文件
    temp_path = os.path.join(project_dir, 'temp_analysis_video.mp4')
    video_file.save(temp_path)
    
    # 关闭之前的视频
    if analysis_cap is not None:
        analysis_cap.release()
    
    # 打开新视频
    analysis_cap = cv2.VideoCapture(temp_path)
    
    if not analysis_cap.isOpened():
        return jsonify({'success': False, 'error': '无法打开视频'}), 400
    
    # 重置统计
    with analysis_lock:
        analysis_stats = {
            'total_people': 0,
            'total_cars': 0,
            'total_motors': 0,
            'analyzed_frames': 0,
            'is_complete': False
        }
    
    # 获取视频信息
    fps = analysis_cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(analysis_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    return jsonify({
        'success': True,
        'fps': fps,
        'total_frames': total_frames
    })

@app.route('/api/start_analysis', methods=['POST'])
def api_start_analysis():
    """开始视频分析"""
    global is_analyzing, analysis_stop_event
    
    if analysis_cap is None or not analysis_cap.isOpened():
        return jsonify({'success': False, 'error': '视频未打开'}), 400
    
    if is_analyzing:
        return jsonify({'success': False, 'error': '分析已在进行中'}), 400
    
    # 重置停止事件
    analysis_stop_event.clear()
    is_analyzing = True
    
    # 启动分析线程
    analysis_thread = threading.Thread(target=analysis_worker, daemon=True)
    analysis_thread.start()
    
    return jsonify({'success': True})

@app.route('/api/stop_analysis', methods=['POST'])
def api_stop_analysis():
    """停止视频分析"""
    global is_analyzing, analysis_stop_event
    
    is_analyzing = False
    analysis_stop_event.set()
    
    return jsonify({'success': True})

@app.route('/api/analysis_status', methods=['GET'])
def api_analysis_status():
    """获取分析状态"""
    with analysis_lock:
        return jsonify({
            'is_complete': analysis_stats['is_complete'],
            'people': analysis_stats['total_people'],
            'cars': analysis_stats['total_cars'],
            'motors': analysis_stats['total_motors'],
            'frames': analysis_stats['analyzed_frames']
        })

@app.route('/api/analysis_frame', methods=['GET'])
def api_analysis_frame():
    """获取分析中的视频帧（带标注）"""
    global analysis_frame
    
    with analysis_frame_lock:
        if analysis_frame is not None:
            ret, buffer = cv2.imencode('.jpg', analysis_frame)
            if ret:
                frame_bytes = buffer.tobytes()
                return Response(frame_bytes, mimetype='image/jpeg')
    
    return jsonify({'error': '无可用帧'}), 404

@app.route('/api/analysis_result', methods=['GET'])
def api_analysis_result():
    """获取分析结果"""
    with analysis_lock:
        total_detections = (analysis_stats['total_people'] + 
                           analysis_stats['total_cars'] + 
                           analysis_stats['total_motors'])
        return jsonify({
            'success': True,
            'total_people': analysis_stats['total_people'],
            'total_cars': analysis_stats['total_cars'],
            'total_motors': analysis_stats['total_motors'],
            'total_detections': total_detections,
            'analyzed_frames': analysis_stats['analyzed_frames']
        })

@app.route('/api/reset_analysis', methods=['POST'])
def api_reset_analysis():
    """重置分析统计"""
    global analysis_cap
    
    with analysis_lock:
        analysis_stats = {
            'total_people': 0,
            'total_cars': 0,
            'total_motors': 0,
            'analyzed_frames': 0,
            'is_complete': False
        }
    
    if analysis_cap is not None and analysis_cap.isOpened():
        analysis_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    return jsonify({'success': True})

def analysis_worker():
    """视频分析工作线程"""
    global is_analyzing, analysis_cap, analysis_stats, analysis_stop_event, model, analysis_frame
    
    print("开始视频统计分析...")
    
    # 确保模型已加载
    if model is None:
        init_model()
    
    if model is None:
        print("模型加载失败")
        with analysis_lock:
            analysis_stats['is_complete'] = True
        return
    
    frame_count = 0
    
    tracker = ObjectTracker()
    
    while is_analyzing and analysis_cap is not None and analysis_cap.isOpened():
        if analysis_stop_event.is_set():
            break
        
        ret, frame = analysis_cap.read()
        
        if not ret:
            print("视频分析完成")
            with analysis_lock:
                analysis_stats['is_complete'] = True
            break
        
        frame_count += 1
        
        if frame_count % 2 == 0:
            try:
                output, orig_img, img, pedestrians_num = target_detect(model, frame)
                
                if output is not None:
                    counts = tracker.update(output, frame)
                    
                    tracked_img = tracker.draw_tracks(img.copy())
                    
                    with analysis_lock:
                        analysis_stats['total_people'] = counts['people']
                        analysis_stats['total_cars'] = counts['cars']
                        analysis_stats['total_motors'] = counts['motors']
                        analysis_stats['analyzed_frames'] = frame_count
                else:
                    tracked_img = frame.copy()
                
                with analysis_frame_lock:
                    analysis_frame = tracked_img.copy()
                        
            except Exception as e:
                print(f"分析帧 {frame_count} 时出错: {e}")
                with analysis_frame_lock:
                    analysis_frame = frame.copy()
                continue
        
        time.sleep(0.01)
    
    with analysis_lock:
        analysis_stats['is_complete'] = True
    
    print(f"视频分析完成: {analysis_stats['total_people']}人, {analysis_stats['total_cars']}车, {analysis_stats['total_motors']}摩托")

def init_model():
    """初始化YOLO模型（自动加载）"""
    global model
    
    if model is not None:
        return True, '模型已加载'
    
    if not MODULES_AVAILABLE:
        return False, '模块未正确导入'
    
    try:
        CUDA = torch.cuda.is_available()
        cfg_path = os.path.join(project_dir, '..', 'yolov3', 'cfg', 'yolov3.cfg')
        weights_path = os.path.join(project_dir, '..', 'yolov3', 'weights', 'yolov3.weights')
        
        if not os.path.exists(cfg_path):
            return False, f'配置文件不存在: {cfg_path}'
        if not os.path.exists(weights_path):
            return False, f'权重文件不存在: {weights_path}'
        
        model = Darknet(cfg_path)
        model.load_weights(weights_path)
        model.net_info["height"] = 416
        
        if CUDA:
            model.cuda()
        model.eval()
        
        return True, '模型加载成功'
        
    except Exception as e:
        return False, str(e)

@app.route('/api/load_model', methods=['POST'])
def api_load_model():
    """加载YOLO模型（手动触发，保持兼容性）"""
    global model
    
    if model is not None:
        return jsonify({'success': True, 'message': '模型已加载'})
    
    success, message = init_model()
    if success:
        broadcast({'type': 'model_loaded'})
    
    return jsonify({'success': success, 'message': message})

@app.route('/api/model_status', methods=['GET'])
def api_model_status():
    """获取模型状态"""
    return jsonify({
        'loaded': model is not None,
        'modules_available': MODULES_AVAILABLE
    })

@app.route('/api/open_video', methods=['POST'])
def api_open_video():
    """打开视频文件"""
    global cap, is_processing, is_paused, stop_event, play_speed
    
    play_speed = 1.0
    is_paused = False
    
    if model is None:
        success, message = init_model()
        if not success:
            return jsonify({'success': False, 'error': f'模型加载失败: {message}'})
    
    if 'video' not in request.files:
        return jsonify({'success': False, 'error': '未提供视频文件'})
    
    video_file = request.files['video']
    
    if video_file.filename == '':
        return jsonify({'success': False, 'error': '文件名不能为空'})
    
    original_ext = os.path.splitext(video_file.filename)[1].lower()
    
    supported_formats = {
        '.mp4': 'mp4',
        '.avi': 'avi', 
        '.flv': 'flv',
        '.mov': 'mov',
        '.wmv': 'wmv',
        '.mkv': 'mkv',
        '.webm': 'webm',
        '.m4v': 'm4v',
        '.mpg': 'mpg',
        '.mpeg': 'mpeg',
        '.3gp': '3gp',
        '.ts': 'ts'
    }
    
    if original_ext not in supported_formats:
        return jsonify({
            'success': False, 
            'error': f'不支持的视频格式: {original_ext}。支持的格式: {", ".join(supported_formats.keys())}'
        })
    
    temp_path = os.path.join(project_dir, f'temp_video{original_ext}')
    video_file.save(temp_path)
    
    if not os.path.exists(temp_path):
        return jsonify({'success': False, 'error': '临时文件保存失败'})
    
    file_size = os.path.getsize(temp_path)
    if file_size < 100:
        os.remove(temp_path)
        return jsonify({'success': False, 'error': '视频文件太小或损坏'})
    
    add_log(f'视频文件已保存: {temp_path}, 大小: {file_size / 1024 / 1024:.2f} MB')
    
    try:
        cap = cv2.VideoCapture(temp_path)
        time.sleep(0.1)
        
        if not cap.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            cap = cv2.VideoCapture(temp_path, fourcc)
            time.sleep(0.2)
            
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(temp_path, cv2.CAP_MJPEG)
                time.sleep(0.2)
                
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(temp_path, cv2.CAP_ANY)
                    time.sleep(0.2)
            
            if not cap.isOpened():
                os.remove(temp_path)
                return jsonify({
                    'success': False, 
                    'error': f'无法打开视频文件。格式 {original_ext} 可能需要安装额外的解码器。请尝试转换为 MP4 或 AVI 格式。'
                })
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        if total_frames < 1:
            cap.release()
            os.remove(temp_path)
            return jsonify({'success': False, 'error': '视频文件中没有帧'})
        
        is_processing = True
        is_paused = False
        stop_event.clear()
        process_thread = threading.Thread(target=process_video, daemon=True)
        process_thread.start()
        
        add_log(f'视频加载成功: {video_file.filename}')
        add_log(f'分辨率: {width}x{height}, FPS: {fps:.1f}, 总帧数: {total_frames}')
        return jsonify({'success': True, 'message': '视频加载成功', 'total_frames': total_frames})
        
    except Exception as e:
        import traceback
        error_msg = f'视频打开失败: {str(e)}\n{traceback.format_exc()}'
        print(error_msg)
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/close_video', methods=['POST'])
def api_close_video():
    """关闭视频"""
    global cap, is_processing, is_paused, stop_event
    
    is_processing = False
    is_paused = False
    stop_event.set()
    
    if cap is not None:
        cap.release()
        cap = None
    
    broadcast({'type': 'status', 'message': '视频已关闭'})
    return jsonify({'success': True, 'message': '视频已关闭'})

@app.route('/api/pause_video', methods=['POST'])
def api_pause_video():
    """暂停视频"""
    global is_paused
    is_paused = True
    return jsonify({'success': True, 'message': '视频已暂停'})

@app.route('/api/resume_video', methods=['POST'])
def api_resume_video():
    """继续播放视频"""
    global is_paused
    is_paused = False
    return jsonify({'success': True, 'message': '视频继续播放'})

@app.route('/api/set_speed', methods=['POST'])
def api_set_speed():
    """设置播放速度"""
    global play_speed
    data = request.get_json()
    speed = data.get('speed', 1.0)
    if 0.1 <= speed <= 5.0:
        play_speed = speed
        return jsonify({'success': True, 'message': f'播放速度设置为 {speed}x', 'speed': speed})
    return jsonify({'success': False, 'error': '速度范围必须在 0.1-5.0 之间'})

@app.route('/api/seek_to', methods=['POST'])
def api_seek_to():
    """跳转到指定帧"""
    global cap
    data = request.get_json()
    frame_num = data.get('frame', 0)
    
    if cap is not None and cap.isOpened():
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_num = max(0, min(frame_num, total_frames - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        return jsonify({'success': True, 'message': f'已跳转到第 {frame_num} 帧', 'current_frame': frame_num})
    return jsonify({'success': False, 'error': '视频未打开'})

@app.route('/api/get_video_info', methods=['GET'])
def api_get_video_info():
    """获取视频信息"""
    global cap, is_paused, play_speed
    
    if cap is not None and cap.isOpened():
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        return jsonify({
            'success': True,
            'fps': fps,
            'total_frames': total_frames,
            'current_frame': current_frame,
            'width': width,
            'height': height,
            'is_paused': is_paused,
            'play_speed': play_speed
        })
    return jsonify({'success': False, 'error': '视频未打开'})

@app.route('/api/update_features', methods=['POST'])
def api_update_features():
    """更新功能开关"""
    global features
    
    data = request.get_json()
    features.update(data)
    
    return jsonify({'success': True, 'features': features})

@app.route('/api/stats')
def api_stats():
    """获取当前统计数据"""
    return jsonify({
        'people': latest_data.get('people', 0),
        'cars': latest_data.get('cars', 0),
        'motors': latest_data.get('motors', 0),
        'traffic_light': latest_data.get('traffic_light', 'none'),
        'violation': latest_data.get('violation', '')
    })

latest_data = {
    'frame': None,
    'people': 0,
    'cars': 0,
    'motors': 0,
    'traffic_light': 'none',
    'violation': '',
    'status': ''
}

@app.route('/api/video_feed')
def video_feed():
    """轮询接口 - 获取视频帧和统计数据"""
    return jsonify(latest_data)

if __name__ == '__main__':
    print("=" * 50)
    print("[交通监控] 智能分析系统 - Web版")
    print("=" * 50)
    
    print("\n正在自动加载YOLO模型...")
    success, message = init_model()
    if success:
        print(f"[OK] {message}")
    else:
        print(f"[ERROR] {message}")
    
    print("\n请访问: http://localhost:5000")
    print("=" * 50)
    
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)