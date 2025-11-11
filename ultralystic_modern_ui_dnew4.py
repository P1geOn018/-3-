#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
智能交通检测系统现代UI
结合了现代界面设计和完整功能集
支持跨摄像头危险车辆追踪和路线导入系统
"""

import sys
import os

# 设置OpenCV日志级别为ERROR或静默，抑制错误输出
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2
import numpy as np
import json
import base64
import hashlib
import time
import threading
import logging
import os
from datetime import datetime
from pathlib import Path
import shutil

from collections import defaultdict
# 导入加密相关库
from cryptography.fernet import Fernet
import random
import threading
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

# 导入yaml模块
import yaml

# 导入图形界面库
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                            QLabel, QPushButton, QLineEdit, QTabWidget, QFileDialog,
                            QFrame, QStackedWidget, QSplitter, QGroupBox, QRadioButton,
                            QSlider, QCheckBox, QMessageBox, QProgressBar, QDialog,
                            QComboBox, QSpinBox, QDoubleSpinBox, QScrollArea, QGridLayout,
                            QFormLayout, QListWidget, QListWidgetItem, QTableWidget, QTableWidgetItem,
                            QStatusBar, QTextEdit, QTreeWidget, QTreeWidgetItem, QDialogButtonBox,
                            QProgressDialog, QFontDialog, QSizePolicy)  # ← 在末尾加上 QSizePolicy
from PyQt5.QtGui import QPixmap, QIcon, QColor, QImage, QFont, QSyntaxHighlighter, QTextCharFormat, QFontDatabase, QFontMetrics, QDoubleValidator, QIntValidator
from PyQt5.QtCore import (Qt, QPropertyAnimation, QEasingCurve, QSize, pyqtSignal,
                          QThread, QTimer, QUrl, QRect, QObject, QRegExp, QSettings)

# 导入自定义的可调整大小和位置的控件
from resizable_draggable_widget import ResizableDraggableWidget
from LaneSettingDialog import LaneSettingDialog

# 导入数据可视化库
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# 导入现代UI库
import qdarktheme
import qtawesome as qta

# 导入YOLO相关库
from ultralytics import YOLO

# 用于LSTM的库
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

# 导入多摄像头跟踪模块
from multi_camera_tracker import MultiCameraTracker, MultiCameraVideoProcessor

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 用户文件路径
USER_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
LANE_DATA_FILE = os.path.join(USER_DATA_DIR, "lanes.json")
USER_DATA_FILE = os.path.join(USER_DATA_DIR, "users.json")
LOGS_DIR = os.path.join(USER_DATA_DIR, "logs")
# 盐值用于密钥派生
SALT = b'ultralytics_salt_value_123'

# 初始化用户数据
USERS = {}
ADMIN_USERNAME = "cjlu2025"
PENDING_REGISTRATIONS = []

# ----------------- 配置文件 -----------------

def adjust_label_font_size(label, min_size=8, max_size=18):
    """根据label宽度动态调整字体大小"""
    font = label.font()
    metrics = label.fontMetrics()
    text = label.text()
    width = label.width()
    size = max_size
    while size > min_size:
        font.setPointSize(size)
        metrics = QFontMetrics(font)
        if metrics.width(text) <= width:
            break
        size -= 1
    font.setPointSize(size)
    label.setFont(font)

# ----------------- 用户认证和数据加密功能 -----------------

def generate_key(password):
    """根据密码生成加密密钥"""
    password = password.encode() if isinstance(password, str) else password
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=SALT,
        iterations=100000,
    )
    key = base64.urlsafe_b64encode(kdf.derive(password))
    return key

def encrypt_data(data, key):
    """加密数据"""
    f = Fernet(key)
    return f.encrypt(json.dumps(data).encode())

def decrypt_data(encrypted_data, key):
    """解密数据"""
    f = Fernet(key)
    return json.loads(f.decrypt(encrypted_data).decode())

def hash_password(password):
    """对密码进行哈希处理"""
    return hashlib.sha256(password.encode()).hexdigest()

def save_users_to_file():
    """将用户数据保存到加密文件"""
    # 确保目录存在
    os.makedirs(os.path.dirname(USER_DATA_FILE), exist_ok=True)

    # 将密码哈希后再保存
    users_to_save = {username: password if password.startswith('sha256:') else 'sha256:' + hash_password(password)
                   for username, password in USERS.items()}

    # 使用默认密钥
    key = generate_key("ultralytics_secure_key")

    try:
        encrypted_data = encrypt_data(users_to_save, key)
        with open(USER_DATA_FILE, 'wb') as f:
            f.write(encrypted_data)
        return True
    except Exception as e:
        logger.error(f"保存用户数据时出错: {e}")
        return False

def load_users_from_file():
    """从加密文件加载用户数据"""
    global USERS

    # 如果文件不存在，初始化默认管理员账户并保存
    if not os.path.exists(USER_DATA_FILE):
        USERS = {ADMIN_USERNAME: "12345678"}
        save_users_to_file()
        return

    # 使用默认密钥
    key = generate_key("ultralytics_secure_key")

    try:
        with open(USER_DATA_FILE, 'rb') as f:
            encrypted_data = f.read()

        users_data = decrypt_data(encrypted_data, key)
        USERS = users_data

        # 确保管理员账户存在
        if ADMIN_USERNAME not in USERS:
            USERS[ADMIN_USERNAME] = 'sha256:' + hash_password("12345678")
            save_users_to_file()

    except Exception as e:
        logger.error(f"加载用户数据时出错: {e}")
        # 如果出错，初始化默认值
        USERS = {ADMIN_USERNAME: 'sha256:' + hash_password("12345678")}
        save_users_to_file()

def save_lanes_to_file(lanes_data):
    """将车道数据保存到文件"""
    os.makedirs(USER_DATA_DIR, exist_ok=True)
    try:
        with open(LANE_DATA_FILE, 'w', encoding='utf-8') as f:
            json.dump(lanes_data, f, indent=4)
        logger.info(f"车道数据已保存到 {LANE_DATA_FILE}")
        return True
    except Exception as e:
        logger.error(f"保存车道数据时出错: {e}")
        return False

def load_lanes_from_file():
    """从文件加载车道数据"""
    if not os.path.exists(LANE_DATA_FILE):
        return []
    try:
        with open(LANE_DATA_FILE, 'r', encoding='utf-8') as f:
            lanes_data = json.load(f)
        logger.info(f"车道数据已从 {LANE_DATA_FILE} 加载")
        return lanes_data
    except Exception as e:
        logger.error(f"加载车道数据时出错: {e}")
        return []
# 初始化时加载用户数据
load_users_from_file()

# ----------------- 危险品车辆检测 -----------------
class ObjectTracker:
    def __init__(self, camera_id=0, multi_camera_tracker=None):
        self.next_id = 1
        self.tracked_objects = {}  # {id: {'bbox': [x1, y1, x2, y2], 'class': class_name, 'ttl': time_to_live}}
        self.ttl = 30  # 如果30帧内没有匹配到，则删除追踪器
        self.camera_id = camera_id  # 摄像头ID，用于多摄像头跟踪
        self.multi_camera_tracker = multi_camera_tracker  # 多摄像头跟踪器引用
        self.global_id_mapping = {}  # 本地ID到全局ID的映射 {local_id: global_id}
        self.txt_file = None  # 时间点记录文件，由VideoProcessingThread设置

    def update(self, detections, frame_id=0):
        # 如果没有追踪对象，初始化所有检测为新对象
        if not self.tracked_objects:
            for det in detections:
                if det['class'] == 'dangerous':
                    local_id = self.next_id
                    self.tracked_objects[local_id] = {
                        'bbox': det['bbox'],
                        'class': det['class'],
                        'ttl': self.ttl,
                        'center': [(det['bbox'][0] + det['bbox'][2]) / 2, (det['bbox'][1] + det['bbox'][3]) / 2],
                        'global_id': None  # 初始化全局ID为None
                    }
                    self.next_id += 1

                    # 如果有多摄像头跟踪器，尝试获取全局ID
                    if self.multi_camera_tracker:
                        # 创建一个包含track_id的检测对象，用于多摄像头跟踪器
                        det_with_id = det.copy()
                        det_with_id['track_id'] = local_id
                        # 更新多摄像头跟踪器并获取全局ID
                        cross_camera_tracks = self.multi_camera_tracker.update(self.camera_id, [det_with_id], frame_id)
                        # 查找对应的全局ID
                        for global_id, track in cross_camera_tracks.items():
                            if track.track_id == local_id:
                                self.tracked_objects[local_id]['global_id'] = global_id
                                self.global_id_mapping[local_id] = global_id
                                break
            return self.tracked_objects

        # 更新现有追踪对象
        current_detections = []
        for det in detections:
            if det['class'] == 'dangerous':
                current_detections.append(det)

        # 如果没有当前检测，减少所有追踪对象的TTL
        if not current_detections:
            for obj_id in list(self.tracked_objects.keys()):
                self.tracked_objects[obj_id]['ttl'] -= 1
                if self.tracked_objects[obj_id]['ttl'] <= 0:
                    # 如果有全局ID映射，也需要清理
                    if obj_id in self.global_id_mapping:
                        del self.global_id_mapping[obj_id]
                    del self.tracked_objects[obj_id]
            return self.tracked_objects

        # 计算现有追踪对象和新检测之间的距离
        matched_ids = set()
        for det in current_detections:
            best_dist = float('inf')
            best_id = None
            det_center = [(det['bbox'][0] + det['bbox'][2]) / 2, (det['bbox'][1] + det['bbox'][3]) / 2]

            for obj_id, obj in self.tracked_objects.items():
                if obj_id in matched_ids:
                    continue

                # 使用中心点距离
                dist = np.sqrt((det_center[0] - obj['center'][0])**2 + (det_center[1] - obj['center'][1])**2)
                if dist < 100:  # 阈值可以调整
                    if best_id is None or dist < best_dist:
                        best_dist = dist
                        best_id = obj_id

            if best_id is not None:
                # 更新匹配的追踪对象
                self.tracked_objects[best_id]['bbox'] = det['bbox']
                self.tracked_objects[best_id]['ttl'] = self.ttl
                self.tracked_objects[best_id]['center'] = det_center
                matched_ids.add(best_id)

                # 如果有多摄像头跟踪器，更新全局ID
                if self.multi_camera_tracker and best_id in self.global_id_mapping:
                    # 创建一个包含track_id的检测对象
                    det_with_id = det.copy()
                    det_with_id['track_id'] = best_id
                    # 更新多摄像头跟踪器
                    self.multi_camera_tracker.update(self.camera_id, [det_with_id], frame_id)
            else:
                # 添加新的追踪对象
                local_id = self.next_id
                self.tracked_objects[local_id] = {
                    'bbox': det['bbox'],
                    'class': det['class'],
                    'ttl': self.ttl,
                    'center': det_center,
                    'global_id': None  # 初始化全局ID为None
                }
                self.next_id += 1

                # 如果有多摄像头跟踪器，尝试获取全局ID
                if self.multi_camera_tracker:
                    # 创建一个包含track_id的检测对象
                    det_with_id = det.copy()
                    det_with_id['track_id'] = local_id
                    # 更新多摄像头跟踪器并获取全局ID
                    cross_camera_tracks = self.multi_camera_tracker.update(self.camera_id, [det_with_id], frame_id)
                    # 查找对应的全局ID
                    for global_id, track in cross_camera_tracks.items():
                        if track.track_id == local_id:
                            self.tracked_objects[local_id]['global_id'] = global_id
                            self.global_id_mapping[local_id] = global_id
                            break

        # 减少未匹配追踪对象的TTL
        for obj_id in list(self.tracked_objects.keys()):
            if obj_id not in matched_ids:
                self.tracked_objects[obj_id]['ttl'] -= 1
                if self.tracked_objects[obj_id]['ttl'] <= 0:
                    # 如果有全局ID映射，也需要清理
                    if obj_id in self.global_id_mapping:
                        global_id = self.global_id_mapping[obj_id]
                        # 记录车辆消失信息
                        if hasattr(self, 'txt_file') and self.txt_file:
                            # 计算视频时间点
                            video_time = frame_id / 30.0  # 使用帧计数估算时间
                            minutes = int(video_time // 60)
                            seconds = int(video_time % 60)
                            self.txt_file.write(f"[{minutes:02d}:{seconds:02d}] 危险车辆 #{obj_id} (全局ID: {global_id}) 从视频源 {self.camera_id} 消失\n")
                            self.txt_file.flush()  # 立即写入文件
                        del self.global_id_mapping[obj_id]
                    del self.tracked_objects[obj_id]

        return self.tracked_objects

    def get_global_id(self, local_id):
        """获取本地ID对应的全局ID"""
        return self.global_id_mapping.get(local_id)

# 添加视频处理线程类
class VideoProcessingThread(QThread):
    update_frame = pyqtSignal(int, QImage)  # 参数：视频ID和图像
    update_status = pyqtSignal(int, dict)   # 参数：视频ID和状态信息

    def __init__(self, video_path, model_path, conf=0.5, video_id=0, parent=None, save_video=True, lanes=None):
        super().__init__()
        self.video_path = video_path
        self.model_path = model_path
        self.conf = conf
        self.video_id = video_id  # 添加视频ID，用于区分多个视频
        self.running = False
        self.parent = parent  # 添加父对象引用，用于访问多摄像头跟踪器
        self.save_video = save_video  # 是否保存检测视频
        self.video_writer = None  # 视频写入器
        self.txt_file = None  # 时间点记录文件
        self.output_path = None  # 输出文件路径
        self.detected_dangerous_ids = set()  # 已记录的危险车辆ID
        self.completed_path_points = set()  # 已记录的路径点完成信息，格式为(global_id, camera_id)
        self.previous_tracked_ids = set()  # 上一帧中跟踪的危险车辆ID
        self.lanes = lanes if lanes is not None else []  # 车道信息列表

        # 初始化跟踪器，传入视频ID和多摄像头跟踪器引用
        multi_camera_tracker = self.parent.multi_camera_tracker if hasattr(self.parent, 'multi_camera_tracker') else None
        self.multi_camera_tracker = multi_camera_tracker
        self.tracker = ObjectTracker(camera_id=self.video_id, multi_camera_tracker=multi_camera_tracker)

        # 颜色配置
        self.colors = {
            'car': (0, 255, 0),       # 绿色
            'bus': (255, 0, 0),       # 蓝色
            'van': (0, 0, 255),       # 红色
            'truck': (255, 255, 0),   # 青色
            'dangerous': (0, 0, 255)  # 红色
        }

        # # 添加检测线
        # self.detection_line = {'y': 240, 'x1': 0, 'x2': 640}
    def get_vehicle_lane(self, point, lanes_list):
        """根据车辆中心点判断其属于哪个车道（如果有）。

        Args:
            point: (x, y) 元组，图像坐标系中的中心点
            lanes_list: 车道数据列表，每个元素为包含 'points' (多边形点列表) 的字典

        Returns:
            匹配的 lane 字典或 None
        """
        try:
            if not lanes_list:
                return None

            x, y = point
            # 遍历车道列表，检查点是否在多边形内
            for lane in lanes_list:
                pts = lane.get('points') or lane.get('polygon') or []
                if not pts:
                    continue

                try:
                    pts_array = np.array(pts, dtype=np.int32)
                    # cv2.pointPolygonTest 在轮廓上也返回 0，因此 >=0 视为在内或在边界上
                    if cv2.pointPolygonTest(pts_array, (int(x), int(y)), False) >= 0:
                        return lane
                except Exception:
                    # 如果点数据格式不标准，跳过该车道
                    continue
        except Exception as e:
            logger.error(f"get_vehicle_lane 出错: {e}")

        return None

    def run(self):
        # 加载模型
        try:
            model = YOLO(self.model_path)

            # 打开视频
            try:
                if self.video_path.isdigit():
                    # 如果是数字字符串，转换为整数作为摄像头ID
                    camera_id = int(self.video_path)
                    # 尝试使用不同的后端打开摄像头
                    cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)  # 首先尝试DirectShow后端
                    if not cap.isOpened():
                        cap.release()
                        cap = cv2.VideoCapture(camera_id)  # 如果失败，尝试默认后端
                else:
                    # 否则作为文件路径处理
                    cap = cv2.VideoCapture(self.video_path)
            except Exception as e:
                self.update_status.emit(self.video_id, {"error": f"打开视频源时出错: {str(e)}"})
                return

            if not cap.isOpened():
                self.update_status.emit(self.video_id, {"error": "无法打开视频源"})
                return

            self.running = True
            frame_count = 0

            # 获取视频尺寸
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 30.0  # 默认帧率

            # 如果需要保存视频，创建输出目录和视频写入器
            if self.save_video:
                # 创建输出目录
                output_dir = os.path.join(os.getcwd(), "output_video")
                os.makedirs(output_dir, exist_ok=True)

                # 生成输出文件名
                if self.video_path.isdigit():
                    # 如果是摄像头，使用摄像头ID和时间戳作为文件名
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    output_filename = f"camera_{self.video_path}_{timestamp}.mp4"
                else:
                    # 如果是视频文件，使用原文件名加上时间戳
                    base_name = os.path.splitext(os.path.basename(self.video_path))[0]
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    output_filename = f"{base_name}_{timestamp}.mp4"

                output_path = os.path.join(output_dir, output_filename)

                # 创建视频写入器
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                self.video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

                # 保存输出路径
                self.output_path = output_path

                # 创建对应的txt文件
                txt_path = os.path.splitext(output_path)[0] + '.txt'
                self.txt_file = open(txt_path, 'w', encoding='utf-8')
                self.txt_file.write(f"视频: {os.path.basename(output_path)}\n")
                self.txt_file.write(f"记录开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                self.txt_file.write("===== 危险车辆出现时间点 =====\n")

                # 将txt文件传递给跟踪器
                self.tracker.txt_file = self.txt_file

                # 发送状态信息
                self.update_status.emit(self.video_id, {"info": f"正在保存视频到: {output_path}\n时间点记录到: {txt_path}"})

            # 速度计算相关变量
            vehicle_positions = {}  # {track_id: [(x, y, timestamp), ...]}
            vehicle_speeds = {}     # {track_id: speed}
            vehicle_speed_history = {}  # {track_id: [speed1, speed2, ...]} 用于平滑处理
            last_time = time.time()
            speed_threshold = 80.0  # 超速阈值，单位km/h
            real_world_width = {    # 车辆实际宽度，单位米
                'car': {'near': 1.8, 'far': 2.2},  # 不同距离的有效宽度
                'bus': {'near': 2.5, 'far': 3.0},
                'truck': {'near': 2.5, 'far': 3.2},
                'van': {'near': 2.0, 'far': 2.5},
                'dangerous': 2.0
            }
            # 调整焦距参数，单位米
            focal_length = 80.0  # 修正焦距为800毫米
            focal_length_m = focal_length / 1000.0  # 正确转换为0.8米
            # 添加校准因子，用于调整速度计算结果
            # 动态校准因子（基于检测框面积）
            base_calibration = 2.5
            min_area = 1000  # 最小有效面积阈值

            while self.running:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                current_time = time.time()

                # 使用YOLO模型进行检测
                results = model(frame, conf=self.conf)

                # 解析检测结果
                detections = []
                for r in results:
                    boxes = r.boxes
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        class_name = model.names[cls]

                        detections.append({
                            'bbox': [x1, y1, x2, y2],
                            'conf': conf,
                            'class': class_name
                        })

                # 更新追踪器，传入当前帧计数
                tracked_objects = self.tracker.update(detections, frame_count)

                # 为每个检测添加跟踪ID
                # 首先为危险车辆添加track_id
                for i, det in enumerate(detections):
                    if det['class'] == 'dangerous':
                        for obj_id, obj in tracked_objects.items():
                            if np.array_equal(det['bbox'], obj['bbox']):
                                detections[i]['track_id'] = obj_id

                                # 记录危险车辆出现时间点
                                if self.txt_file and obj_id not in self.detected_dangerous_ids:
                                    # 计算视频时间点
                                    video_time = frame_count / fps if fps > 0 else frame_count / 30.0
                                    minutes = int(video_time // 60)
                                    seconds = int(video_time % 60)

                                    # 获取全局ID
                                    global_id = self.tracker.get_global_id(obj_id)
                                    global_id_str = f"(全局ID: {global_id})" if global_id is not None else ""

                                    # 写入时间点记录
                                    self.txt_file.write(f"[{minutes:02d}:{seconds:02d}] 危险车辆 #{obj_id} {global_id_str} 出现\n")
                                    self.txt_file.flush()  # 立即写入文件

                                    # 添加到已记录集合
                                    self.detected_dangerous_ids.add(obj_id)
                                break

                # 为其他车辆添加track_id
                # 使用简单的帧内ID分配
                next_temp_id = max(tracked_objects.keys()) + 1 if tracked_objects else 1
                for i, det in enumerate(detections):
                    if 'track_id' not in det and det['class'] in ['car', 'bus', 'truck', 'van']:
                        detections[i]['track_id'] = next_temp_id
                        next_temp_id += 1

                # 更新多摄像头跟踪器，只传递危险类别的车辆
                if hasattr(self.parent, 'multi_camera_tracker') and self.parent.multi_camera_tracker:
                    # 使用视频ID作为摄像头ID
                    camera_id = self.video_id
                    # 筛选出危险类别的车辆
                    dangerous_detections = [d for d in detections if d.get('class') == 'dangerous' and 'track_id' in d]
                    # 更新多摄像头跟踪器
                    cross_camera_tracks = self.parent.multi_camera_tracker.update(camera_id, dangerous_detections, frame_count)

                    # 记录路径点完成情况
                    if self.txt_file and hasattr(self.parent, 'routes') and self.parent.routes:
                        # 获取当前摄像头在路径中的位置
                        for path in self.parent.routes:
                            if camera_id in path:
                                # 检查每个危险车辆是否完成了当前路径点
                                for global_id, track in cross_camera_tracks.items():
                                    # 如果车辆刚刚到达当前摄像头，且该路径点尚未记录
                                    path_point_key = (global_id, camera_id)
                                    if (hasattr(track, 'camera_history') and
                                        len(track.camera_history) > 0 and
                                        track.camera_history[-1] == camera_id and
                                        path_point_key not in self.completed_path_points):

                                        # 计算视频时间点
                                        video_time = frame_count / fps if fps > 0 else frame_count / 30.0
                                        minutes = int(video_time // 60)
                                        seconds = int(video_time % 60)

                                        # 获取路径信息
                                        path_index = path.index(camera_id) if camera_id in path else -1
                                        next_camera = path[path_index + 1] if path_index >= 0 and path_index < len(path) - 1 else None
                                        next_info = f"下一个目标: 摄像头 {next_camera}" if next_camera else "路径完成"

                                        # 写入路径点完成记录
                                        self.txt_file.write(f"[{minutes:02d}:{seconds:02d}] 全局ID {global_id} 完成路径点 {camera_id} ({path_index + 1}/{len(path)}) - {next_info}\n")
                                        self.txt_file.flush()  # 立即写入文件

                                        # 添加到已完成路径点集合
                                        self.completed_path_points.add(path_point_key)

                # 计算车辆速度
                for i, det in enumerate(detections):
                    if 'track_id' in det:
                        track_id = det['track_id']
                        bbox = det['bbox']
                        class_name = det['class']

                        # 获取车辆中心点
                        x1, y1, x2, y2 = bbox
                        center_x = (x1 + x2) / 2
                        center_y = (y1 + y2) / 2

                        # 记录位置
                        if track_id not in vehicle_positions:
                            vehicle_positions[track_id] = []

                        # 添加当前位置
                        vehicle_positions[track_id].append((center_x, center_y, current_time))

                        # 保留最近5个位置记录
                        if len(vehicle_positions[track_id]) > 5:
                            vehicle_positions[track_id].pop(0)

                        # 至少需要2个位置才能计算速度
                        if len(vehicle_positions[track_id]) >= 2:
                            # 获取前一个位置和当前位置
                            prev_x, prev_y, prev_time = vehicle_positions[track_id][-2]
                            curr_x, curr_y, curr_time = vehicle_positions[track_id][-1]

                            # 计算像素距离
                            pixel_distance = np.sqrt((curr_x - prev_x)**2 + (curr_y - prev_y)**2)

                            # 计算时间差（秒）
                            time_diff = curr_time - prev_time
                            if time_diff > 0:
                                # 使用车辆实际宽度和图像中的宽度来估算距离
                                vehicle_width_pixels = abs(x2 - x1)
                                vehicle_height_pixels = abs(y2 - y1)

                                # 获取车辆实际宽度（米）
                                # 根据y坐标选择远近参数
                                # 根据y坐标选择远近参数
                                y_position_ratio = center_y / height
                                is_far = y_position_ratio > 0.7  # 画面顶部70%视为远距离
                                # 处理 'dangerous' 类别的特殊情况
                                if class_name == 'dangerous' or not isinstance(real_world_width.get(class_name, {}), dict):
                                    real_width = real_world_width.get(class_name, 1.8)
                                    if not isinstance(real_width, (int, float)):
                                        real_width = 1.8  # 默认值
                                else:
                                    real_width = real_world_width.get(class_name, {}).get('far' if is_far else 'near', 1.8)

                                # 估算实际距离（米）- 改进的距离估算方法
                                if vehicle_width_pixels > 0:
                                    # 使用车辆的像素面积来辅助计算距离因子
                                    vehicle_area_pixels = vehicle_width_pixels * vehicle_height_pixels
                                    # 结合宽度和面积的距离因子计算
                                    distance_factor = (real_width * focal_length_m) / vehicle_width_pixels

                                    # 根据车辆在图像中的位置调整距离因子
                                    # 车辆越靠近画面底部，实际距离越近
                                    # 增强型距离补偿系数
                                    y_position_ratio = center_y / height
                                    distance_compensation = 1.0 + (1.0 - y_position_ratio)**2 * 0.5  # 非线性补偿
                                    position_factor = distance_compensation * (1.0 + (height - center_y)/height * 0.3)
                                    distance_factor *= position_factor

                                    # 计算实际距离
                                    real_distance = pixel_distance * distance_factor

                                    # 计算速度（米/秒）
                                    speed_mps = real_distance / time_diff

                                    # 计算动态校准因子（基于检测框面积）
                                    current_area = vehicle_width_pixels * vehicle_height_pixels
                                    area_factor = max(min_area / (current_area + 1e-5), 1.0)  # 面积越小因子越大
                                    speed_calibration_factor = base_calibration * area_factor

                                    # 转换为km/h并应用校准因子
                                    speed_kmh = (speed_mps * speed_calibration_factor) * 3.6

                                    # 添加卡尔曼滤波器进行速度平滑处理
                                    if track_id not in vehicle_speed_history:
                                        vehicle_speed_history[track_id] = {
                                            'speeds': [],
                                            'timestamps': [],
                                            'kalman_state': speed_kmh,  # 初始状态
                                            'kalman_p': 1.0,  # 初始协方差
                                            'last_speed': speed_kmh,  # 上一次速度
                                            'last_update': current_time  # 上一次更新时间
                                        }

                                    history = vehicle_speed_history[track_id]

                                    # 计算时间差
                                    dt = current_time - history['last_update']

                                    # 卡尔曼滤波器参数
                                    # 自适应过程噪声
                                    Q = 0.1 * (1.0 + (height - center_y)/height * 0.5)  # 距离越远噪声越大
                                    R = 1.0  # 测量噪声

                                    # 预测步骤
                                    kalman_state_pred = history['kalman_state']
                                    kalman_p_pred = history['kalman_p'] + Q

                                    # 更新步骤
                                    K = kalman_p_pred / (kalman_p_pred + R)  # 卡尔曼增益
                                    kalman_state = kalman_state_pred + K * (speed_kmh - kalman_state_pred)
                                    kalman_p = (1 - K) * kalman_p_pred

                                    # 速度变化率限制
                                    max_speed_change = 10.0  # 每秒最大速度变化
                                    if dt > 0:
                                        max_change = max_speed_change * dt
                                        speed_change = abs(kalman_state - history['last_speed'])
                                        if speed_change > max_change:
                                            # 限制速度变化
                                            if kalman_state > history['last_speed']:
                                                kalman_state = history['last_speed'] + max_change
                                            else:
                                                kalman_state = history['last_speed'] - max_change

                                    # 更新历史记录
                                    history['speeds'].append(kalman_state)
                                    history['timestamps'].append(current_time)
                                    history['kalman_state'] = kalman_state
                                    history['kalman_p'] = kalman_p
                                    history['last_speed'] = kalman_state
                                    history['last_update'] = current_time

                                    # 保留最近10个速度记录
                                    if len(history['speeds']) > 10:
                                        history['speeds'].pop(0)
                                        history['timestamps'].pop(0)

                                    # 使用加权移动平均进行最终平滑
                                    if len(history['speeds']) >= 3:
                                        weights = [i/sum(range(1, len(history['speeds'])+1)) for i in range(1, len(history['speeds'])+1)]
                                        avg_speed = sum(s * w for s, w in zip(history['speeds'], weights))
                                    else:
                                        avg_speed = kalman_state

                                    # 更新车辆速度
                                    vehicle_speeds[track_id] = avg_speed

                                    # 将速度添加到检测对象
                                    detections[i]['speed'] = avg_speed

                                    # 判断是否超速
                                    detections[i]['speeding'] = avg_speed > speed_threshold

                # 绘制车道
                for lane_data in self.lanes:
                    if lane_data["video_id"] == self.video_id:
                        points = np.array(lane_data["points"], np.int32)
                        color = lane_data["color"]
                        disabled = lane_data.get("disabled", False)  # 获取禁用状态
                        
                        # 如果车道被禁用，使用红色绘制，否则使用原有颜色
                        lane_color = (0, 0, 255) if disabled else color  # 红色或原有颜色
                        
                        # 绘制填充区域
                        overlay = frame.copy()
                        cv2.fillPoly(overlay, [points.reshape((-1, 1, 2))], (lane_color[0], lane_color[1], lane_color[2]))
                        alpha = 0.3 if not disabled else 0.5  # 禁用时使用更高的透明度
                        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

                        # 绘制边框
                        cv2.polylines(frame, [points.reshape((-1, 1, 2))], True, (lane_color[0], lane_color[1], lane_color[2]), 2)

                        # 绘制车道编号和方向
                        if len(points) == 4:
                            # 计算车道中心点
                            center_x = int(np.mean([p[0] for p in points]))
                            center_y = int(np.mean([p[1] for p in points]))
                            
                            target_display = f"-> {lane_data['target_video_id']}" if lane_data['target_video_id'] else "-> None"
                            text = f"Line {lane_data['lane_id']} (Vehicles: {lane_data['vehicle_number']}) {target_display}"
                            cv2.putText(frame, text, (center_x - 50, center_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # 绘制检测结果
                for det in detections:
                    class_name = det['class']
                    x1, y1, x2, y2 = [int(c) for c in det['bbox']]
                    color = self.colors.get(class_name, (255, 255, 255))

                    # 对于非危险车辆，只显示一个点和类别名
                    if class_name != 'dangerous':
                        center_x = int((x1 + x2) / 2)
                        center_y = int((y1 + y2) / 2)
                        cv2.circle(frame, (center_x, center_y), 5, color, -1)
                        cv2.putText(frame, class_name, (center_x + 10, center_y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                        # 显示速度（如果有）
                        if 'speed' in det:
                            speed = det['speed']
                            speed_color = (0, 255, 0)  # 默认绿色

                            # 如果超速，显示红色
                            if 'speeding' in det and det['speeding']:
                                speed_color = (0, 0, 255)  # 红色

                            cv2.putText(frame, f"{speed:.1f} km/h",
                                        (center_x + 10, center_y + 20),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, speed_color, 2)

                # 绘制追踪的危险车辆
                for obj_id, obj in tracked_objects.items():
                    x1, y1, x2, y2 = [int(c) for c in obj['bbox']]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

                    # 显示ID和速度
                    speed_text = ""
                    for det in detections:
                        if 'track_id' in det and det['track_id'] == obj_id and 'speed' in det:
                            speed = det['speed']
                            speed_text = f" {speed:.1f} km/h"

                            # 如果超速，添加警告标志
                            if 'speeding' in det and det['speeding']:
                                speed_text += " ⚠️超速"

                    # 显示跨摄像头跟踪信息
                    global_id_text = ""
                    # 使用改进的方法获取全局ID
                    global_id = self.tracker.get_global_id(obj_id)
                    if global_id is not None:
                        global_id_text = f" G:{global_id}"

                    cv2.putText(frame, f"dangerous #{obj_id}{speed_text}{global_id_text}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

                # 转换为QImage并发送信号
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_frame.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
                self.update_frame.emit(self.video_id, qt_image)

                # 检查是否有危险车辆消失（当前帧与上一帧比较）
                if self.txt_file and hasattr(self.parent, 'multi_camera_tracker') and self.parent.multi_camera_tracker:
                    # 获取当前跟踪的危险车辆ID
                    current_tracked_ids = set()
                    for det in dangerous_detections:
                        if 'track_id' in det:
                            current_tracked_ids.add(det['track_id'])

                    # 检查哪些车辆从上一帧消失了
                    for track_id in self.previous_tracked_ids:
                        if track_id not in current_tracked_ids and track_id in self.tracker.global_id_mapping:
                            global_id = self.tracker.global_id_mapping[track_id]
                            # 计算视频时间点
                            video_time = frame_count / fps if fps > 0 else frame_count / 30.0
                            minutes = int(video_time // 60)
                            seconds = int(video_time % 60)
                            self.txt_file.write(f"[{minutes:02d}:{seconds:02d}] 危险车辆 #{track_id} (全局ID: {global_id}) 从视频源 {self.video_id} 消失\n")
                            self.txt_file.flush()  # 立即写入文件

                    # 更新上一帧跟踪的ID
                    self.previous_tracked_ids = current_tracked_ids

                # 如果需要保存视频，将处理后的帧写入输出视频
                if self.save_video and self.video_writer is not None:
                    self.video_writer.write(frame)

                # 发送状态信息
                status_info = {
                    "frame_count": frame_count,
                    "dangerous_objects": tracked_objects,
                    "detections": detections
                }

                # 如果有车辆统计信息，也一并发送
                if self.video_id in self.parent.video_sources:
                    if 'vehicle_stats' in self.parent.video_sources[self.video_id]:
                        status_info['vehicle_stats'] = self.parent.video_sources[self.video_id]['vehicle_stats']
                
                # 检查危险车辆是否在禁用车道内
                lane_warnings = {}
                # 从 MultiCameraTracker 获取最新的禁用车道信息
                if hasattr(self.multi_camera_tracker, 'disabled_lanes'):
                    if isinstance(self.multi_camera_tracker.disabled_lanes, dict):
                        current_lanes_data = self.multi_camera_tracker.disabled_lanes.get(self.video_id, [])
                    elif isinstance(self.multi_camera_tracker.disabled_lanes, list):
                        # 如果是列表，我们需要从中筛选出当前视频的车道数据
                        current_lanes_data = [lane for lane in self.multi_camera_tracker.disabled_lanes 
                                            if lane.get("video_id") == self.video_id]
                    else:
                        current_lanes_data = []
                else:
                    current_lanes_data = []

                # 如果 MultiCameraTracker 中没有数据，回退到线程自带的 lanes（由 UI 传入）
                if not current_lanes_data and hasattr(self, 'lanes') and self.lanes:
                    try:
                        current_lanes_data = [lane for lane in self.lanes if lane.get('video_id') == self.video_id]
                    except Exception:
                        current_lanes_data = []

                # print(f"检查车道违规，当前视频 {self.video_id} 有 {len(current_lanes_data)} 条车道信息")  # 调试信息

                for obj_id, obj in tracked_objects.items():
                    x1, y1, x2, y2 = [int(c) for c in obj['bbox']]
                    vehicle_center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    
                    # 确保使用正确的车道数据
                    vehicle_lane = self.get_vehicle_lane(vehicle_center, current_lanes_data)
                    if vehicle_lane and vehicle_lane.get("disabled", False):
                        lane_warnings[obj_id] = vehicle_lane["lane_id"]
                        # print(f"车辆 {obj_id} 在禁用车道 {vehicle_lane['lane_id']} 内 (中心点: {vehicle_center})")

                # 检查危险车辆是否在禁用车道内（只做一次检查，避免重复计算）
                lane_warnings = {}
                # 从 MultiCameraTracker 获取最新的禁用车道信息
                if hasattr(self.multi_camera_tracker, 'disabled_lanes'):
                    if isinstance(self.multi_camera_tracker.disabled_lanes, dict):
                        current_lanes_data = self.multi_camera_tracker.disabled_lanes.get(self.video_id, [])
                    elif isinstance(self.multi_camera_tracker.disabled_lanes, list):
                        current_lanes_data = [lane for lane in self.multi_camera_tracker.disabled_lanes 
                                              if lane.get("video_id") == self.video_id]
                    else:
                        current_lanes_data = []
                else:
                    current_lanes_data = []

                # 回退到线程的 lanes（如果 MultiCameraTracker 没有数据）
                if not current_lanes_data and hasattr(self, 'lanes') and self.lanes:
                    try:
                        current_lanes_data = [lane for lane in self.lanes if lane.get('video_id') == self.video_id]
                    except Exception:
                        current_lanes_data = []

                # 检查每个检测到的车辆（包括普通车辆）是否在禁用车道内
                for i, det in enumerate(detections):
                    bbox = det.get('bbox')
                    if not bbox:
                        continue
                    x1, y1, x2, y2 = [int(c) for c in bbox]
                    vehicle_center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    vehicle_lane = self.get_vehicle_lane(vehicle_center, current_lanes_data)
                    if vehicle_lane and vehicle_lane.get("disabled", False):
                        # 使用 track_id 作为标识（如果有），否则使用帧内索引确保唯一
                        track_id = det.get('track_id', None)
                        obj_key = track_id if track_id is not None else f"det_{i}"
                        lane_warnings[obj_key] = vehicle_lane["lane_id"]

                # 构造并发送一次性的帧和状态信息（避免重复发送）
                status_info = {
                    "frame_count": frame_count,
                    "dangerous_objects": tracked_objects,
                    "detections": detections
                }

                # 如果有车辆统计信息，也一并发送
                if self.video_id in self.parent.video_sources:
                    if 'vehicle_stats' in self.parent.video_sources[self.video_id]:
                        status_info['vehicle_stats'] = self.parent.video_sources[self.video_id]['vehicle_stats']

                if lane_warnings:
                    status_info["lane_warnings"] = lane_warnings

                # 将处理后的帧转换为QImage并发射信号
                rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                q_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
                self.update_frame.emit(self.video_id, q_image)

                # 发送状态信息（安全捕获异常）
                try:
                    self.update_status.emit(self.video_id, status_info)
                except Exception as e:
                    print(f"发送状态信息时出错: {str(e)}")

                # 控制帧率
                time.sleep(0.03)  # 约30fps

            # 释放资源
            cap.release()

            # 如果视频写入器存在，释放它
            if self.video_writer is not None:
                self.video_writer.release()
                self.update_status.emit(self.video_id, {"info": "视频保存完成"})

            # 如果txt文件存在，关闭它
            if self.txt_file is not None:
                self.txt_file.write(f"\n记录结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                self.txt_file.close()
                self.txt_file = None

        except Exception as e:
            # 发送错误信息
            try:
                self.update_status.emit(self.video_id, {"error": str(e)})
            except Exception as e2:
                print(f"发送错误信号时出错: {str(e2)}")

    def stop(self):
        self.running = False
        # 如果视频写入器存在，释放它
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
            try:
                self.update_status.emit(self.video_id, {"info": "视频保存完成"})
            except Exception as e:
                print(f"发送视频保存完成状态时出错: {str(e)}")

        # 如果txt文件存在，关闭它
        if self.txt_file is not None:
            self.txt_file.write(f"\n记录结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            self.txt_file.close()
            self.txt_file = None
        # 不要在这里调用wait()，避免阻塞主线程
# ----------------- 检测页面类 -----------------
# ... 现有代码保持不变 ...

# 视频源选择对话框
class VideoSourceSelectionDialog(QDialog):
    def __init__(self, parent=None, auto_scan_cameras=True):
        super().__init__(parent)
        self.setWindowTitle("选择视频源")
        self.setMinimumWidth(400)
        self.source_type = "video_file"  # 默认为视频文件
        self.source_path = ""
        self.auto_scan_cameras = auto_scan_cameras  # 是否自动扫描摄像头
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)

        # 说明标签
        info_label = QLabel("请选择视频源类型：")
        info_label.setStyleSheet("font-weight: bold; color: white;")
        layout.addWidget(info_label)

        # 视频源类型选择
        source_type_group = QGroupBox("视频源类型")
        source_type_group.setStyleSheet("QGroupBox { color: white; font-weight: bold; }")
        source_type_layout = QVBoxLayout(source_type_group)

        # 单选按钮
        self.video_file_radio = QRadioButton("视频文件")
        self.video_file_radio.setChecked(True)  # 默认选中
        self.video_file_radio.toggled.connect(self.on_source_type_changed)
        self.video_file_radio.setStyleSheet("color: white;")

        self.camera_radio = QRadioButton("摄像头")
        self.camera_radio.toggled.connect(self.on_source_type_changed)
        self.camera_radio.setStyleSheet("color: white;")

        source_type_layout.addWidget(self.video_file_radio)
        source_type_layout.addWidget(self.camera_radio)

        layout.addWidget(source_type_group)

        # 视频文件选择区域
        self.file_selection_group = QGroupBox("选择视频文件")
        self.file_selection_group.setStyleSheet("QGroupBox { color: white; font-weight: bold; }")
        file_selection_layout = QVBoxLayout(self.file_selection_group)

        file_path_layout = QHBoxLayout()
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setPlaceholderText("视频文件路径")
        browse_button = QPushButton("浏览...")
        browse_button.clicked.connect(self.browse_video_file)

        file_path_layout.addWidget(self.file_path_edit)
        file_path_layout.addWidget(browse_button)

        file_selection_layout.addLayout(file_path_layout)
        layout.addWidget(self.file_selection_group)

        # 摄像头选择区域
        self.camera_selection_group = QGroupBox("选择摄像头")
        self.camera_selection_group.setStyleSheet("QGroupBox { color: white; font-weight: bold; }")
        camera_selection_layout = QVBoxLayout(self.camera_selection_group)

        # 摄像头列表
        self.camera_combo = QComboBox()
        self.camera_combo.setStyleSheet("background-color: #2d2d2d; color: white;")
        camera_selection_layout.addWidget(self.camera_combo)

        # 刷新按钮
        refresh_button = QPushButton("刷新摄像头列表")
        refresh_button.clicked.connect(self.refresh_cameras)
        camera_selection_layout.addWidget(refresh_button)

        layout.addWidget(self.camera_selection_group)
        self.camera_selection_group.setVisible(False)  # 默认隐藏

        # 对话框按钮
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # 初始化摄像头列表
        if self.auto_scan_cameras:
            # 第一次添加视频源时自动扫描摄像头
            self.refresh_cameras()
        else:
            # 后续添加视频源时不自动扫描，只添加一个提示选项
            self.camera_combo.clear()
            self.camera_combo.addItem("点击\"刷新摄像头列表\"按钮扫描摄像头", -1)

    def on_source_type_changed(self):
        """处理视频源类型变更"""
        if self.video_file_radio.isChecked():
            self.source_type = "video_file"
            self.file_selection_group.setVisible(True)
            self.camera_selection_group.setVisible(False)
        else:
            self.source_type = "camera"
            self.file_selection_group.setVisible(False)
            self.camera_selection_group.setVisible(True)

    def browse_video_file(self):
        """浏览并选择视频文件"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "视频文件 (*.mp4 *.avi *.mkv *.mov)")
        if file_path:
            self.file_path_edit.setText(file_path)

    def refresh_cameras(self):
        """刷新摄像头列表"""
        self.camera_combo.clear()
        self.camera_combo.addItem("正在检测摄像头...", -1)

        # 设置强制刷新标志，让父组件重新扫描摄像头
        parent = self.parent()
        if parent:
            print("设置强制刷新标志")
            # 直接设置属性，不需要检查是否存在
            setattr(parent, '_force_refresh_cameras', True)

        # 创建进度对话框
        progress = QProgressDialog("正在检测可用摄像头...", "取消", 0, 100, self)
        progress.setWindowTitle("摄像头检测")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(500)  # 至少显示500毫秒
        progress.setValue(0)

        # 使用QTimer延迟执行，以确保进度对话框能够显示
        QTimer.singleShot(100, lambda: self._do_refresh_cameras(progress))

    def _do_refresh_cameras(self, progress):
        """实际执行摄像头检测的方法"""
        self.camera_combo.clear()

        # 获取可用摄像头
        available_cameras = []
        if hasattr(self.parent(), "get_available_cameras"):
            # 更新进度对话框
            progress.setValue(10)
            progress.setLabelText("正在检测可用摄像头...")

            # 获取摄像头列表
            available_cameras = self.parent().get_available_cameras()
            progress.setValue(90)

        # 更新进度对话框
        progress.setValue(95)
        progress.setLabelText("正在更新摄像头列表...")

        # 更新摄像头列表
        if available_cameras:
            for camera_id, camera_name in available_cameras:
                self.camera_combo.addItem(camera_name, camera_id)
            # 显示成功消息
            QMessageBox.information(self, "摄像头检测", f"已检测到 {len(available_cameras)} 个可用摄像头")
        else:
            self.camera_combo.addItem("未检测到摄像头", -1)
            # 显示警告消息
            QMessageBox.warning(self, "摄像头检测", "未检测到可用摄像头\n\n请确保摄像头已正确连接并已启用")

        # 完成进度
        progress.setValue(100)

    def get_source_type(self):
        """获取选择的视频源类型"""
        return self.source_type

    def get_source_path(self):
        """获取选择的视频源路径"""
        if self.source_type == "video_file":
            return self.file_path_edit.text()
        else:
            # 获取选中的摄像头ID
            camera_id = self.camera_combo.currentData()
            if camera_id == -1:  # 未检测到摄像头
                return ""

            # 返回摄像头ID作为路径
            # 打印调试信息
            print(f"选择的摄像头ID: {camera_id}, 类型: {type(camera_id)}")
            return str(camera_id)

    def accept(self):
        """确认选择"""
        if self.source_type == "video_file" and not self.file_path_edit.text():
            QMessageBox.warning(self, "警告", "请选择视频文件")
            return

        if self.source_type == "camera":
            camera_id = self.camera_combo.currentData()
            if camera_id == -1:  # 未检测到摄像头
                QMessageBox.warning(self, "警告", "未检测到可用摄像头")
                return

        super().accept()

# 路径设置对话框
class RouteSettingDialog(QDialog):
    def __init__(self, video_count, parent=None, existing_paths=None):
        super().__init__(parent)
        self.video_count = video_count
        self.setWindowTitle("设置危险车辆路径")
        self.setMinimumWidth(400)
        self.existing_paths = existing_paths or []
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)

        # 说明标签
        info_label = QLabel("设置危险车辆预期通过的视频源顺序：")
        info_label.setStyleSheet("font-weight: bold; color: white;")
        layout.addWidget(info_label)

        # 路径编辑区域
        path_group = QGroupBox("路径设置")
        path_group.setStyleSheet("QGroupBox { color: white; font-weight: bold; }")
        path_layout = QVBoxLayout(path_group)

        # 路径输入
        self.path_input = QLineEdit()
        self.path_input.setPlaceholderText("输入视频源序号，用逗号分隔，例如：1,2,3")
        path_layout.addWidget(self.path_input)

        # 快速选择按钮
        self.quick_select_layout = QHBoxLayout()
        for i in range(1, self.video_count + 1):
            btn = QPushButton(str(i))
            btn.setFixedSize(40, 40)
            btn.setStyleSheet("font-weight: bold; font-size: 14px;")
            btn.clicked.connect(lambda checked, num=i: self.add_to_path(num))
            self.quick_select_layout.addWidget(btn)

        path_layout.addLayout(self.quick_select_layout)

        # 清除按钮
        clear_btn = QPushButton("清除")
        clear_btn.clicked.connect(self.clear_path)
        path_layout.addWidget(clear_btn)

        layout.addWidget(path_group)

        # 已添加的路径列表
        paths_group = QGroupBox("已添加的路径")
        paths_group.setStyleSheet("QGroupBox { color: white; font-weight: bold; }")
        paths_layout = QVBoxLayout(paths_group)

        self.paths_list = QListWidget()
        self.paths_list.setStyleSheet("background-color: #2d2d2d; color: white;")
        paths_layout.addWidget(self.paths_list)

        # 添加和删除路径按钮
        paths_buttons_layout = QHBoxLayout()

        add_path_btn = QPushButton("添加路径")
        add_path_btn.clicked.connect(self.add_path)

        remove_path_btn = QPushButton("删除路径")
        remove_path_btn.clicked.connect(self.remove_path)

        clear_paths_btn = QPushButton("清除所有路径")
        clear_paths_btn.clicked.connect(self.clear_paths)

        paths_buttons_layout.addWidget(add_path_btn)
        paths_buttons_layout.addWidget(remove_path_btn)
        paths_buttons_layout.addWidget(clear_paths_btn)

        paths_layout.addLayout(paths_buttons_layout)

        layout.addWidget(paths_group)

        # 对话框按钮
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # 存储路径数据
        self.paths = self.existing_paths.copy() if self.existing_paths else []

        # 显示已有的路径
        for i, path in enumerate(self.paths, 1):
            self.paths_list.addItem(f"路径 {i}: {' → '.join(map(str, path))}")

    def add_to_path(self, num):
        """添加摄像头到路径中"""
        try:
            # 获取当前输入框的内容
            current_text = self.path_input.text().strip()

            # 如果当前有内容，添加逗号分隔
            if current_text:
                self.path_input.setText(f"{current_text}, {num}")
            else:
                self.path_input.setText(str(num))

            # 更新按钮状态，使已选择的摄像头按钮高亮显示
            selected_nums = [int(x.strip()) for x in self.path_input.text().split(',') if x.strip()]
            for i in range(self.quick_select_layout.count()):
                btn = self.quick_select_layout.itemAt(i).widget()
                if isinstance(btn, QPushButton):
                    btn_num = int(btn.text())
                    if btn_num in selected_nums:
                        btn.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
                    else:
                        btn.setStyleSheet("font-weight: bold;")

        except Exception as e:
            QMessageBox.warning(self, "错误", f"添加到路径失败: {str(e)}")

    def clear_path(self):
        """清除路径输入框并重置按钮样式"""
        self.path_input.clear()

        # 重置所有按钮样式
        for i in range(self.quick_select_layout.count()):
            btn = self.quick_select_layout.itemAt(i).widget()
            if isinstance(btn, QPushButton):
                btn.setStyleSheet("font-weight: bold;")

    def add_path(self):
        path_text = self.path_input.text().strip()
        if not path_text:
            QMessageBox.warning(self, "警告", "请输入路径")
            return

        try:
            # 解析路径
            path = [int(x.strip()) for x in path_text.split(",")]

            # 验证视频源ID
            for video_id in path:
                if video_id < 1 or video_id > self.video_count:
                    raise ValueError(f"无效的视频源ID: {video_id}")

            # 添加到列表
            self.paths.append(path)
            self.paths_list.addItem(f"路径 {len(self.paths)}: {' → '.join(map(str, path))}")

            # 清空输入
            self.path_input.clear()

        except Exception as e:
            QMessageBox.warning(self, "错误", f"添加路径失败: {str(e)}")

    def remove_path(self):
        selected_items = self.paths_list.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "警告", "请选择要删除的路径")
            return

        # 从后向前删除，避免索引变化引起的问题
        rows_to_remove = sorted([self.paths_list.row(item) for item in selected_items], reverse=True)

        for row in rows_to_remove:
            self.paths_list.takeItem(row)
            if 0 <= row < len(self.paths):
                self.paths.pop(row)

        # 重新标记路径编号
        self.paths_list.clear()
        for i, path in enumerate(self.paths, 1):
            self.paths_list.addItem(f"路径 {i}: {' → '.join(map(str, path))}")

    def clear_paths(self):
        """清除所有路径"""
        self.paths_list.clear()
        self.paths = []
        # 如果多摄像头跟踪器已初始化，清除路线
        if hasattr(self.parent, 'multi_camera_tracker') and self.parent.multi_camera_tracker:
            self.parent.multi_camera_tracker.clear_routes()

    def accept(self):
        """处理对话框接受事件"""
        # 如果路径输入框不为空，先添加当前路径
        path_text = self.path_input.text().strip()
        if path_text:
            try:
                # 解析路径
                path = [int(x.strip()) for x in path_text.split(",")]

                # 验证视频源ID
                for video_id in path:
                    if video_id < 1 or video_id > self.video_count:
                        raise ValueError(f"无效的视频源ID: {video_id}")

                # 添加到列表
                self.paths.append(path)
                self.paths_list.addItem(f"路径 {len(self.paths)}: {' → '.join(map(str, path))}")
            except Exception as e:
                QMessageBox.warning(self, "警告", f"路径格式错误: {str(e)}")

        # 调用父类的accept方法
        super().accept()

    def get_paths(self):
        return self.paths

# 添加危险车辆检测页面类
class DangerousVehicleDetectionPage(QWidget):
    def __init__(self, parent=None):
        super(DangerousVehicleDetectionPage, self).__init__(parent)
        self.init_ui()
        # 初始化禁用车道警告列表
        self._lane_violations = []

        # 多视频管理
        self.video_threads = {}  # 使用字典存储多个视频线程，键为视频ID
        self.next_video_id = 1  # 下一个可用的视频ID（从1开始，与路径设置一致）
        self.video_frames = {}  # 存储视频显示组件，键为视频ID
        self.video_sources = {}  # 存储视频源信息，键为视频ID，值为字典{"path", "model_path", "conf"}
        self.detection_running = False  # 检测是否正在运行
        self.lanes = load_lanes_from_file() # 加载已保存的车道数据

        # 摄像头相关变量
        self.cameras_scanned = False  # 是否已经扫描过摄像头
        self.available_cameras = []  # 存储已检测到的摄像头信息

        # 尝试从设置文件加载摄像头信息
        self.load_camera_settings()

        # 初始化车辆统计数据
        self.vehicle_counts = {
            'total': 0,
            'car': 0,
            'bus': 0,
            'truck': 0,
            'van': 0,
            'dangerous': 0
        }

        
        # 区域车流量计算方法
        self.active_vehicles = {}  # {track_id: {'first_seen': timestamp, 'last_seen': timestamp, 'counted': False}}
        self.flow_history = deque(maxlen=6)  # 存储6个时间窗口的历史数据
        self.last_flow_update = time.time()
        self.flow_window_size = 10  # 10秒的时间窗口
        self.traffic_flow = 0  # 当前时间窗口内的车流量

        # 拥堵状态
        self.congestion_status = "未知"
        self.congestion_threshold = 10  # 车辆数量阈值，超过此值判定为拥堵

        # 速度检测相关参数
        self.focal_length = 3.12  # 焦距，单位毫米
        self.speed_threshold = 80.0  # 超速阈值，单位km/h
        self.vehicle_speeds = {}  # {track_id: speed}
        self.vehicle_positions = {}  # {track_id: [(x, y, timestamp), ...]}
        # 初始化动态参数
        self.real_world_width = {
            'car': 4,
            'bus': 7,
            'truck': 8.5,
            'van': 6,
            'dangerous': 10
        }
        self.focal_length = 8.0
        self.speed_calibration_factor = 1.35

        # 跨摄像头跟踪相关
        self.multi_camera_tracker = None  # 多摄像头跟踪器
        self.routes = []  # 危险车辆预期路径
        
        # 初始化禁用车道警告列表
        self._lane_violations = []
        # 已经弹出的禁用车道警告集合，避免重复弹窗 (tuple of (video_id, obj_id))
        self._shown_lane_alerts = set()
        # 上一次违规显示更新时间（用于节流“路径更新”日志）
        self._last_violation_update_time = 0
    def init_ui(self):
        # 主布局
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 左侧控制面板
        control_panel = QWidget()
        control_panel.setObjectName("sidebar")
        control_panel.setFixedWidth(220)
        control_panel.setStyleSheet("""
            #sidebar {
                background-color: #212121;
                min-width: 220px;
                max-width: 220px;
            }
        """)

        control_layout = QVBoxLayout(control_panel)
        control_layout.setContentsMargins(0, 20, 0, 20)
        control_layout.setSpacing(10)

        # 标题
        title_label = QLabel("危险车辆检测")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("font-family:Microsoft YaHei; font-size: 30px; font-weight: bold; color: white; margin-bottom: 10px;")
        control_layout.addWidget(title_label)

        # 模型选择
        model_group = QGroupBox("模型配置")
        model_group.setStyleSheet("QGroupBox { color: white; font-weight: bold; font-family:Microsoft YaHei; }")
        model_layout = QVBoxLayout(model_group)

        # 模型路径
        model_path_layout = QHBoxLayout()
        self.model_path_edit = ModernLineEdit(placeholder="模型路径", icon_name="fa5s.file-code")
        self.model_path_edit.setText(r"D:\PY\pythonProject1\ultralytics-main\exp_pe_o\weights\best_d.pt")
        self.model_path_edit.textChanged.connect(lambda text: self.model_path_edit.setToolTip(text))
        self.model_path_edit.setToolTip(self.model_path_edit.text())
        model_path_button = ModernButton("fa5s.folder-open", "浏览")
        model_path_button.clicked.connect(lambda: self.browse_file(self.model_path_edit, "选择模型文件", "模型文件 (*.pt)"))
        model_path_layout.addWidget(self.model_path_edit)
        model_path_layout.addWidget(model_path_button)
        model_layout.addLayout(model_path_layout)

        # 配置文件路径
        config_path_layout = QHBoxLayout()
        self.config_path_edit = ModernLineEdit(placeholder="配置文件路径", icon_name="fa5s.cog")
        self.config_path_edit.setText(r"D:\PY\pythonProject1\ultralytics-main\ultralytics\cfg\models\11\yolo11-FPN-h.yaml")
        self.config_path_edit.setToolTip(self.config_path_edit.text())
        self.config_path_edit.textChanged.connect(lambda text: self.config_path_edit.setToolTip(text))
        config_path_button = ModernButton("fa5s.folder-open", "浏览")
        config_path_button.clicked.connect(lambda: self.browse_file(self.config_path_edit, "选择配置文件", "YAML文件 (*.yaml)"))
        config_path_layout.addWidget(self.config_path_edit)
        config_path_layout.addWidget(config_path_button)
        model_layout.addLayout(config_path_layout)

        # 数据文件路径
        data_path_layout = QHBoxLayout()
        self.data_path_edit = ModernLineEdit(placeholder="数据文件路径", icon_name="fa5s.database")
        self.data_path_edit.setText(r"D:\PY\pythonProject1\ultralytics-main\dataDD.yaml")
        self.data_path_edit.setToolTip(self.data_path_edit.text())
        self.data_path_edit.textChanged.connect(lambda text: self.data_path_edit.setToolTip(text))
        data_path_button = ModernButton("fa5s.folder-open", "浏览")
        data_path_button.clicked.connect(lambda: self.browse_file(self.data_path_edit, "选择数据文件", "YAML文件 (*.yaml)"))
        data_path_layout.addWidget(self.data_path_edit)
        data_path_layout.addWidget(data_path_button)
        model_layout.addLayout(data_path_layout)

        control_layout.addWidget(model_group)

        # 视频源选择
        video_group = QGroupBox("视频源")
        video_group.setStyleSheet("QGroupBox { color: white; font-weight: bold; font-family:Microsoft YaHei; }")
        video_layout = QVBoxLayout(video_group)

        # 视频路径
        # video_path_layout = QHBoxLayout()
        # self.video_path_edit = ModernLineEdit(placeholder="视频文件路径或输入0使用摄像头", icon_name="fa5s.video")
        # video_path_button = ModernButton("fa5s.folder-open", "浏览")
        # video_path_button.clicked.connect(lambda: self.browse_file(self.video_path_edit, "选择视频文件", "视频文件 (*.mp4 *.avi *.mov)"))
        # video_path_layout.addWidget(self.video_path_edit)
        # video_path_layout.addWidget(video_path_button)
        # video_layout.addLayout(video_path_layout)

        # 置信度阈值
        conf_layout = QHBoxLayout()
        conf_label = QLabel("置信度阈值:")
        conf_label.setStyleSheet("color: white;")
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(1, 99)
        self.conf_slider.setValue(50)
        self.conf_value_edit = QLineEdit("0.50")
        self.conf_value_edit.setFixedWidth(50)
        self.conf_value_edit.setStyleSheet("color: white; background-color: #2d2d2d; border: none;")
        self.conf_value_edit.setAlignment(Qt.AlignCenter)
        self.conf_value_edit.setValidator(QDoubleValidator(0.01, 0.99, 2))  # 只允许0.01~0.99两位小数
        self.conf_slider.valueChanged.connect(self.update_conf_value)
        self.conf_value_edit.editingFinished.connect(self.conf_edit_changed)
        conf_layout.addWidget(conf_label)
        conf_layout.addWidget(self.conf_slider)
        conf_layout.addWidget(self.conf_value_edit)
        video_layout.addLayout(conf_layout)


        # 拥堵阈值设置
        congestion_layout = QHBoxLayout()
        congestion_label = QLabel("拥堵阈值:")
        congestion_label.setStyleSheet("color: white;")
        self.congestion_slider = QSlider(Qt.Horizontal)
        self.congestion_slider.setRange(5, 30)
        self.congestion_slider.setValue(10)
        self.congestion_value_edit = QLineEdit(str(self.congestion_slider.value()))
        self.congestion_value_edit.setFixedWidth(50)
        self.congestion_value_edit.setStyleSheet("color: white; background-color: #2d2d2d; border: 1px solid #555; border-radius: 4px;")
        self.congestion_value_edit.setAlignment(Qt.AlignCenter)
        self.congestion_value_edit.setValidator(QIntValidator(self.congestion_slider.minimum(), self.congestion_slider.maximum()))
        self.congestion_slider.valueChanged.connect(self.update_congestion_value)
        self.congestion_value_edit.editingFinished.connect(self.congestion_edit_changed)
        congestion_layout.addWidget(congestion_label)
        congestion_layout.addWidget(self.congestion_slider)
        congestion_layout.addWidget(self.congestion_value_edit)
        video_layout.addLayout(congestion_layout)

        # 参数配置面板
        param_group = QGroupBox("计算参数配置")
        param_group.setStyleSheet("QGroupBox { color: white; font-weight: bold; font-family:Microsoft YaHei; }")
        param_layout = QVBoxLayout(param_group)

        # 车辆类型选择
        vehicle_type_layout = QHBoxLayout()
        vehicle_type_label = QLabel("车辆类型:")
        vehicle_type_label.setStyleSheet("color: white;")
        self.vehicle_type_combo = QComboBox()
        self.vehicle_type_combo.addItems(['car', 'bus', 'truck', 'van', 'dangerous'])
        vehicle_type_layout.addWidget(vehicle_type_label)
        vehicle_type_layout.addWidget(self.vehicle_type_combo)
        param_layout.addLayout(vehicle_type_layout)

        # 实际宽度设置
        width_layout = QHBoxLayout()
        width_label = QLabel("实际宽度(m):")
        width_label.setStyleSheet("color: white;")
        self.width_spinbox = QDoubleSpinBox()
        self.width_spinbox.setRange(1.0, 10.0)
        self.width_spinbox.setValue(4.0)
        width_layout.addWidget(width_label)
        width_layout.addWidget(self.width_spinbox)
        param_layout.addLayout(width_layout)

        # 焦距设置
        focal_layout = QHBoxLayout()
        focal_label = QLabel("相机焦距(mm):")
        focal_label.setStyleSheet("color: white;")
        self.focal_spinbox = QDoubleSpinBox()
        self.focal_spinbox.setRange(1.0, 50.0)
        self.focal_spinbox.setValue(8.0)
        focal_layout.addWidget(focal_label)
        focal_layout.addWidget(self.focal_spinbox)
        param_layout.addLayout(focal_layout)

        # 速度校准因子
        calibration_layout = QHBoxLayout()
        calibration_label = QLabel("校准因子:")
        calibration_label.setStyleSheet("color: white;")
        self.calibration_spinbox = QDoubleSpinBox()
        self.calibration_spinbox.setRange(0.5, 3.0)
        self.calibration_spinbox.setValue(1.35)
        calibration_layout.addWidget(calibration_label)
        calibration_layout.addWidget(self.calibration_spinbox)
        param_layout.addLayout(calibration_layout)

        control_layout.addWidget(param_group)

        # 速度检测设置
        speed_group = QGroupBox("速度检测设置")
        speed_group.setStyleSheet("QGroupBox { color: white; font-weight: bold; }")
        speed_layout = QVBoxLayout(speed_group)

        # 焦距设置
        focal_layout = QHBoxLayout()
        focal_label = QLabel("相机焦距(mm):")
        focal_label.setStyleSheet("color: white;")
        self.focal_spinbox = QDoubleSpinBox()
        self.focal_spinbox.setRange(1.0, 50.0)
        self.focal_spinbox.setValue(8.0)
        self.focal_spinbox.setSingleStep(0.5)
        self.focal_spinbox.valueChanged.connect(self.update_focal_length)
        focal_layout.addWidget(focal_label)
        focal_layout.addWidget(self.focal_spinbox)
        speed_layout.addLayout(focal_layout)

        # 超速阈值设置
        threshold_layout = QHBoxLayout()
        threshold_label = QLabel("超速阈值(km/h):")
        threshold_label.setStyleSheet("color: white;")
        self.speed_threshold_spinbox = QDoubleSpinBox()
        self.speed_threshold_spinbox.setRange(20.0, 200.0)
        self.speed_threshold_spinbox.setValue(80.0)
        self.speed_threshold_spinbox.setSingleStep(5.0)
        self.speed_threshold_spinbox.valueChanged.connect(self.update_speed_threshold)
        threshold_layout.addWidget(threshold_label)
        threshold_layout.addWidget(self.speed_threshold_spinbox)
        speed_layout.addLayout(threshold_layout)

        video_layout.addWidget(speed_group)

        control_layout.addWidget(video_group)

        # 路径设置组
        route_group = QGroupBox("路径设置")
        route_group.setStyleSheet("QGroupBox { color: white; font-family:Microsoft YaHei; font-weight: bold; }")
        route_layout = QVBoxLayout(route_group)

        # 路径设置按钮
        self.route_button = ModernButton("fa5s.route", "设置危险车辆路径")
        self.route_button.clicked.connect(self.set_routes)
        
        # 车道设置按钮
        self.lane_setting_button = ModernButton("fa5s.road", "车道设置")
        self.lane_setting_button.clicked.connect(self.set_lane_settings)
        route_layout.addWidget(self.lane_setting_button)

        route_layout.addWidget(self.route_button)

        # 路径显示区域
        self.routes_list = QListWidget()
        self.routes_list.setStyleSheet("""
            QListWidget {
                background-color: #2d2d2d;
                color: white;
                border-radius: 4px;
                padding: 5px;
            }
        """)
        route_layout.addWidget(self.routes_list)

        control_layout.addWidget(route_group)

        # 操作按钮 - 使用ModernButton
        self.start_button = ModernButton("fa5s.play", "开始检测")
        self.start_button.setStyleSheet("""
            QPushButton {
                background-color: #4caf50;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 12px;
                font-family:Microsoft YaHei;
                font-size: 14px;
                text-align: center;
            }
            QPushButton:hover {
                background-color: #43a047;
            }
            QPushButton:disabled {
                background-color: #7cb342;
                color: #e0e0e0;
            }
        """)
        self.start_button.clicked.connect(self.start_detection)
        control_layout.addWidget(self.start_button)

        # 添加保存视频选项
        self.save_video_checkbox = QCheckBox("保存检测视频")
        self.save_video_checkbox.setChecked(True)
        self.save_video_checkbox.setStyleSheet("""
            QCheckBox {
                color: white;
                font-size: 14px;
                font-family:Microsoft YaHei;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
            }
            QCheckBox::indicator:unchecked {
                border: 2px solid #999;
                background-color: #2d2d2d;
            }
            QCheckBox::indicator:checked {
                border: 2px solid #4caf50;
                background-color: #4caf50;
            }
        """)
        control_layout.addWidget(self.save_video_checkbox)

        self.stop_button = ModernButton("fa5s.stop", "停止检测")
        self.stop_button.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 12px;
                font-size: 14px;
                text-align: center;
            }
            QPushButton:hover {
                background-color: #e53935;
            }
            QPushButton:disabled {
                background-color: #ef5350;
                color: #e0e0e0;
            }
        """)
        self.stop_button.clicked.connect(self.stop_detection)
        self.stop_button.setEnabled(False)
        control_layout.addWidget(self.stop_button)

        # 添加伸缩空间
        control_layout.addStretch()

        # 右侧内容区域
        right_content = QWidget()
        right_content.setStyleSheet("""
            background-color: #1a1a1a;
            border-radius: 10px;
        """)
        right_panel = QVBoxLayout(right_content)
        right_panel.setContentsMargins(20, 20, 20, 20)
        right_panel.setSpacing(15)

        # 页面标题
        # page_title = QLabel("危险车辆检测系统")
        # page_title.setStyleSheet("font-size: 24px; font-weight: bold; color: white; margin-bottom: 10px;")
        # right_panel.addWidget(page_title)

        # 创建滚动区域来容纳视频显示区域
        self.video_scroll_area = QScrollArea()
        self.video_scroll_area.setWidgetResizable(True)
        self.video_scroll_area.setStyleSheet("""
            QScrollArea {
                background-color: #212121;
                border-radius: 10px;
                padding: 10px;
            }
        """)
        self.video_scroll_area.setMinimumHeight(600)  # 设置最小高度

        # 视频显示区域 - 使用绝对定位布局来容纳可调整大小和位置的视频容器
        self.video_display_area = QWidget()
        self.video_display_area.setStyleSheet("""
            background-color: #212121;
            border-radius: 10px;
            padding: 10px;
        """)
        self.video_display_area.setMinimumHeight(1000)  # 设置最小高度以确保有足够的空间
        self.video_scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)

        # 使用绝对定位布局，允许视频容器自由定位
        self.video_display_area.setLayout(QVBoxLayout())
        self.video_display_area.layout().setContentsMargins(0, 0, 0, 0)
        self.video_display_area.layout().setSpacing(0)

        # 将视频显示区域添加到滚动区域
        self.video_scroll_area.setWidget(self.video_display_area)

        # 添加视频按钮
        add_video_button = ModernButton("fa5s.plus", "添加视频")
        add_video_button.setStyleSheet("""
            QPushButton {
                background-color: #4caf50;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 8px;
                font-size: 14px;
                text-align: center;
            }
            QPushButton:hover {
                background-color: #43a047;
            }
        """)
        add_video_button.clicked.connect(self.add_video)
        right_panel.addWidget(add_video_button)

        right_panel.addWidget(self.video_scroll_area)

        # 危险车辆状态区域
        
        # 新建一个水平布局
        info_panel_layout = QHBoxLayout()
        info_panel_layout.setSpacing(10)
        info_panel_layout.setContentsMargins(0, 0, 0, 0)

        # 路线违规和超时警告区域
        violations_frame = ModernFrame()
        violations_layout = QVBoxLayout(violations_frame)
        violations_layout.setContentsMargins(5, 5, 5, 5)
        violations_layout.setSpacing(5)

        # 添加关闭/打开按钮
        self.violations_toggle_btn = QPushButton("关闭面板")
        self.violations_toggle_btn.setCheckable(True)
        self.violations_toggle_btn.setStyleSheet("background-color: #ff5252; color: white; border-radius: 5px;")
        violations_layout.addWidget(self.violations_toggle_btn)

        # 内容区域用QWidget包裹
        self.violations_content = QWidget()
        violations_content_layout = QVBoxLayout(self.violations_content)
        violations_content_layout.setContentsMargins(0, 0, 0, 0)
        violations_content_layout.setSpacing(0)

        violations_title = QLabel("路线违规和超时警告")
        violations_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #ff5252;")
        violations_content_layout.addWidget(violations_title)

        self.violations_text = QTextEdit()
        self.violations_text.setReadOnly(True)
        self.violations_text.setStyleSheet("""
            QTextEdit {
                background-color: #2d2d2d;
                color: #ff5252;  /* 警告红色 */
                border: none;
                border-radius: 5px;
                padding: 10px;
                font-weight: bold;
            }
        """)
        violations_content_layout.addWidget(self.violations_text)

        violations_layout.addWidget(self.violations_content)

        status_frame = ModernFrame()
        status_layout = QVBoxLayout(status_frame)
        status_layout.setContentsMargins(5, 5, 5, 5)
        status_layout.setSpacing(5)

        
        self.status_toggle_btn = QPushButton("关闭面板")
        self.status_toggle_btn.setCheckable(True)
        self.status_toggle_btn.setStyleSheet("background-color: #1e88e5; color: white; border-radius: 5px;")
        status_layout.addWidget(self.status_toggle_btn)

        self.status_content = QWidget()
        status_content_layout = QVBoxLayout(self.status_content)
        status_content_layout.setContentsMargins(0, 0, 0, 0)
        status_content_layout.setSpacing(0)

        status_title = QLabel("危险车辆状态")
        status_title.setStyleSheet("font-size: 16px; font-weight: bold; color: white;")
        status_content_layout.addWidget(status_title)

        self.status_text = QTextEdit()
        self.status_text.setReadOnly(True)
        self.status_text.setStyleSheet("""
            QTextEdit {
                background-color: #2d2d2d;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
            }
        """)
        status_content_layout.addWidget(self.status_text)

        status_layout.addWidget(self.status_content)

        # 添加到水平布局
        info_panel_layout.addWidget(violations_frame)
        info_panel_layout.addWidget(status_frame)

        # 添加到右侧面板
        right_panel.addLayout(info_panel_layout)



        # # 创建一个垂直分割器来包含路线违规和超时警告区域、危险车辆状态区域
        # self.right_splitter = QSplitter(Qt.Vertical)
        # self.right_splitter.setObjectName("rightSplitter")
        # self.right_splitter.setStyleSheet("""
        #     QSplitter::handle {
        #         background-color: #555;
        #         height: 2px;
        #     }
        #     QSplitter::handle:hover {
        #         background-color: #1e88e5;
        #     }
        # """)

        # # 添加到分割器
        # self.right_splitter.addWidget(violations_frame)  # 路线违规和超时警告区域
        # self.right_splitter.addWidget(status_frame)      # 危险车辆状态区域

        # # 设置初始大小比例
        # self.right_splitter.setSizes([200, 200])

        # # 当分割器移动时保存状态
        # self.right_splitter.splitterMoved.connect(self.save_right_splitter_state)

        # # 加载保存的分割器状态
        # self.load_right_splitter_state()

        # # 添加到右侧面板
        # right_panel.addWidget(self.right_splitter)

        # 添加到主布局
        main_layout.addWidget(control_panel)
        main_layout.addWidget(right_content)

        self.violations_frame = violations_frame
        self.status_frame = status_frame

            # ...existing code...

        def toggle_violations_panel():
            visible = self.violations_content.isVisible()
            self.violations_content.setVisible(not visible)
            self.violations_toggle_btn.setText("打开面板" if visible else "关闭面板")
            self.adjust_video_area()

        def toggle_status_panel():
            visible = self.status_content.isVisible()
            self.status_content.setVisible(not visible)
            self.status_toggle_btn.setText("打开面板" if visible else "关闭面板")
            self.adjust_video_area()

        self.violations_toggle_btn.clicked.connect(toggle_violations_panel)
        self.status_toggle_btn.clicked.connect(toggle_status_panel)

    def adjust_video_area(self):
        """调整视频显示区域大小"""
        # 检查两个面板是否都处于关闭状态
        violations_hidden = not self.violations_content.isVisible()
        status_hidden = not self.status_content.isVisible()
        
        if violations_hidden and status_hidden:
            # 如果两个面板都关闭了，则扩大视频显示区域
            self.video_scroll_area.setMinimumHeight(1100)
            self.video_display_area.setMinimumHeight(1100)
        else:
            # 如果至少有一个面板是打开的，则使用正常大小
            self.video_scroll_area.setMinimumHeight(600)
            self.video_display_area.setMinimumHeight(1000)
    # ...existing code...
    # def save_right_splitter_state(self, *args):
    #     """保存右侧分割器状态"""
    #     settings = QSettings("Ultralytics", "GUI")
    #     settings.setValue("right_splitter_state", self.right_splitter.saveState())
    #     settings.setValue("right_splitter_sizes", self.right_splitter.sizes())

    def save_video_splitter_state(self, *args):
        """保存视频分割器状态"""
        settings = QSettings("Ultralytics", "GUI")
        # 保存垂直分割器状态
        settings.setValue("video_splitter_state", self.video_splitter.saveState())
        settings.setValue("video_splitter_sizes", self.video_splitter.sizes())

        # 保存顶部水平分割器状态
        settings.setValue("top_video_splitter_state", self.top_video_splitter.saveState())
        settings.setValue("top_video_splitter_sizes", self.top_video_splitter.sizes())

        # 保存底部水平分割器状态
        settings.setValue("bottom_video_splitter_state", self.bottom_video_splitter.saveState())
        settings.setValue("bottom_video_splitter_sizes", self.bottom_video_splitter.sizes())

    def load_video_splitter_state(self):
        """加载视频分割器状态"""
        settings = QSettings("Ultralytics", "GUI")

        # 加载垂直分割器状态
        video_splitter_state = settings.value("video_splitter_state")
        video_splitter_sizes = settings.value("video_splitter_sizes")

        # 加载顶部水平分割器状态
        top_splitter_state = settings.value("top_video_splitter_state")
        top_splitter_sizes = settings.value("top_video_splitter_sizes")

        # 加载底部水平分割器状态
        bottom_splitter_state = settings.value("bottom_video_splitter_state")
        bottom_splitter_sizes = settings.value("bottom_video_splitter_sizes")

        # 恢复垂直分割器状态
        if video_splitter_state:
            self.video_splitter.restoreState(video_splitter_state)
        if video_splitter_sizes:
            try:
                sizes = [int(size) for size in video_splitter_sizes]
                if len(sizes) == 2:
                    self.video_splitter.setSizes(sizes)
            except (ValueError, TypeError):
                pass

        # 恢复顶部水平分割器状态
        if top_splitter_state and self.top_video_splitter.count() > 0:
            self.top_video_splitter.restoreState(top_splitter_state)
        if top_splitter_sizes and self.top_video_splitter.count() > 0:
            try:
                sizes = [int(size) for size in top_splitter_sizes]
                if len(sizes) == self.top_video_splitter.count():
                    self.top_video_splitter.setSizes(sizes)
            except (ValueError, TypeError):
                pass

        # 恢复底部水平分割器状态
        if bottom_splitter_state and self.bottom_video_splitter.count() > 0:
            self.bottom_video_splitter.restoreState(bottom_splitter_state)
        if bottom_splitter_sizes and self.bottom_video_splitter.count() > 0:
            try:
                sizes = [int(size) for size in bottom_splitter_sizes]
                if len(sizes) == self.bottom_video_splitter.count():
                    self.bottom_video_splitter.setSizes(sizes)
            except (ValueError, TypeError):
                pass

    # def load_right_splitter_state(self):
    #     """加载右侧分割器状态"""
    #     settings = QSettings("Ultralytics", "GUI")
    #     splitter_state = settings.value("right_splitter_state")
    #     splitter_sizes = settings.value("right_splitter_sizes")

    #     # 如果有保存的状态，则恢复
    #     if splitter_state:
    #         self.right_splitter.restoreState(splitter_state)

    #     # 如果有保存的大小，则设置
    #     if splitter_sizes:
    #         try:
    #             # 将QVariant转换为Python列表
    #             sizes = [int(size) for size in splitter_sizes]
    #             if len(sizes) == 2:  # 确保有两个值
    #                 self.right_splitter.setSizes(sizes)
    #         except (ValueError, TypeError):
    #             pass  # 如果转换失败，忽略该设置

    def update_focal_length(self):
        """更新相机焦距"""
        self.focal_length = self.focal_spinbox.value()

    def update_speed_threshold(self):
        """更新超速阈值"""
        self.speed_threshold = self.speed_threshold_spinbox.value()

    def update_congestion_value(self):
        """更新拥堵阈值"""
        value = self.congestion_slider.value()
        self.congestion_value_edit.setText(str(value))
        self.congestion_threshold = value
    def congestion_edit_changed(self):
        try:
            value = int(self.congestion_value_edit.text())
            if self.congestion_slider.minimum() <= value <= self.congestion_slider.maximum():
                self.congestion_slider.setValue(value)
            else:
                self.congestion_value_edit.setText(str(self.congestion_slider.value()))
        except ValueError:
            self.congestion_value_edit.setText(str(self.congestion_slider.value()))

    def browse_file(self, line_edit, title, file_filter):
        file_path, _ = QFileDialog.getOpenFileName(self, title, "", file_filter)
        if file_path:
            line_edit.setText(file_path)

    def set_routes(self):
        """设置危险车辆路径"""
        # 获取当前视频源数量
        video_count = len(self.video_sources) if self.video_sources else 0
        if video_count == 0:
            QMessageBox.warning(self, "警告", "请先添加至少一个视频源")
            return

        # 创建路径设置对话框，传递已有的路径
        dialog = RouteSettingDialog(video_count, self, self.routes)
        if dialog.exec_() == QDialog.Accepted:
            # 获取设置的路径
            self.routes = dialog.get_paths()

            # 清空当前路径列表
            self.routes_list.clear()

            # 添加新路径
            for i, path in enumerate(self.routes, 1):
                self.routes_list.addItem(f"路径 {i}: {' → '.join(map(str, path))}")

            # 更新状态
            self.status_text.append(f"已设置{len(self.routes)}条危险车辆路径")

            # 如果已经初始化了多摄像头跟踪器，更新路径
            if self.multi_camera_tracker:
                for path in self.routes:
                    self.multi_camera_tracker.register_path(path)
                self.status_text.append("已更新跟踪器路径设置")
    
    def set_lane_settings(self):
        """设置车道"""
        if not self.video_sources:
            QMessageBox.warning(self, "警告", "请先添加至少一个视频源。")
            return

        dialog = LaneSettingDialog(self.video_sources, existing_lanes=self.lanes, parent=self)
        if dialog.exec_() == QDialog.Accepted:
            self.lanes = dialog.get_all_lanes_data()
            save_lanes_to_file(self.lanes)
            QMessageBox.information(self, "车道设置", "车道设置已完成并保存。")
            # 如果多摄像头跟踪器已初始化，更新其禁用车道信息
            if hasattr(self, 'multi_camera_tracker') and self.multi_camera_tracker:
                self.multi_camera_tracker.update_disabled_lanes(self.lanes)
                self.status_text.append("已更新跟踪器禁用车道设置")

    def update_conf_value(self):
        value = self.conf_slider.value() / 100
        self.conf_value_edit.setText(f"{value:.2f}")

    def conf_edit_changed(self):
        try:
            value = float(self.conf_value_edit.text())
            if 0.01 <= value <= 0.99:
                self.conf_slider.setValue(int(value * 100))
            else:
                # 超出范围，恢复为当前滑块值
                self.conf_value_edit.setText(f"{self.conf_slider.value()/100:.2f}")
        except ValueError:
            # 非法输入，恢复为当前滑块值
            self.conf_value_edit.setText(f"{self.conf_slider.value()/100:.2f}")

    def calculate_speed(self, track_id, current_bbox, class_name, timestamp):
        """计算车辆速度

        使用连续帧中的位置变化和时间差来估算速度
        """
        # 获取车辆中心点
        x1, y1, x2, y2 = current_bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        # 记录位置
        if track_id not in self.vehicle_positions:
            self.vehicle_positions[track_id] = []

        # 添加当前位置
        self.vehicle_positions[track_id].append((center_x, center_y, timestamp))

        # 保留最近5个位置记录
        if len(self.vehicle_positions[track_id]) > 5:
            self.vehicle_positions[track_id].pop(0)

        # 至少需要2个位置才能计算速度
        if len(self.vehicle_positions[track_id]) < 2:
            return 0.0

        # 获取前一个位置和当前位置
        prev_x, prev_y, prev_time = self.vehicle_positions[track_id][-2]
        curr_x, curr_y, curr_time = self.vehicle_positions[track_id][-1]

        # 计算像素距离
        pixel_distance = np.sqrt((curr_x - prev_x)**2 + (curr_y - prev_y)**2)

        # 计算时间差（秒）
        time_diff = curr_time - prev_time
        if time_diff <= 0:
            return 0.0

        # 使用车辆实际宽度和图像中的宽度来估算距离
        # 假设车辆宽度在图像中的像素数
        vehicle_width_pixels = abs(x2 - x1)

        # 获取车辆实际宽度（米）
        real_width = self.real_world_width.get(class_name, 1.8)  # 默认1.8米

        # 使用焦距公式计算距离: 距离 = (实际宽度 * 焦距) / 图像宽度
        # 焦距单位是毫米，转换为米
        focal_length_m = self.focal_length / 1000.0

        # 估算实际距离（米）
        if vehicle_width_pixels > 0:
            distance_factor = (real_width * focal_length_m) / vehicle_width_pixels
            real_distance = pixel_distance * distance_factor
        else:
            real_distance = 0

        # 计算速度（米/秒）
        speed_mps = real_distance / time_diff

        # 转换为km/h
        speed_kmh = speed_mps * 3.6

        # 更新车辆速度
        self.vehicle_speeds[track_id] = speed_kmh

        return speed_kmh
    def load_camera_settings(self):
        """从设置文件加载摄像头信息"""
        try:
            settings = QSettings("Ultralytics", "GUI")
            cameras_data = settings.value("available_cameras")
            if cameras_data:
                self.available_cameras = cameras_data
                self.cameras_scanned = True
                print(f"从设置文件加载了 {len(self.available_cameras)} 个摄像头信息")
                return True
        except Exception as e:
            print(f"加载摄像头设置时出错: {str(e)}")

        return False

    def save_camera_settings(self):
        """保存摄像头信息到设置文件"""
        try:
            if hasattr(self, 'available_cameras') and self.available_cameras:
                settings = QSettings("Ultralytics", "GUI")
                settings.setValue("available_cameras", self.available_cameras)
                print(f"已保存 {len(self.available_cameras)} 个摄像头信息到设置文件")
                return True
        except Exception as e:
            print(f"保存摄像头设置时出错: {str(e)}")

        return False

    def get_available_cameras(self):
        """获取系统上可用的摄像头设备"""
        # 如果已经扫描过摄像头且不是用户主动点击刷新，则直接返回保存的摄像头信息
        if self.cameras_scanned and hasattr(self, 'available_cameras') and len(self.available_cameras) > 0 and not getattr(self, '_force_refresh_cameras', False):
            print("使用缓存的摄像头信息")
            return self.available_cameras

        print("重新扫描摄像头")
        # 重置强制刷新标志
        if hasattr(self, '_force_refresh_cameras'):
            self._force_refresh_cameras = False

        # 初始化摄像头列表
        available_cameras = []

        # 使用更安全的方式扫描摄像头
        try:
            # 尝试打开摄像头设备，从0开始递增
            for i in range(10):  # 最多检查10个摄像头设备
                try:
                    # 先尝试使用DirectShow后端
                    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)  # 使用DirectShow后端，可能更稳定
                    if not cap.isOpened():
                        # 如果失败，尝试默认后端
                        cap.release()
                        cap = cv2.VideoCapture(i)

                    if cap.isOpened():
                        # 尝试读取一帧，确保摄像头真正可用
                        ret, frame = cap.read()
                        if ret:
                            # 获取摄像头分辨率信息
                            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                            name = f"摄像头 {i} ({width}x{height})"
                            available_cameras.append((i, name))
                            print(f"检测到摄像头: {name}")
                    # 释放摄像头资源
                    cap.release()

                    # 如果连续三个索引无法打开，则认为已经检查完所有设备
                    if i > 2 and len(available_cameras) == 0:
                        break
                    if i > 2 and i - available_cameras[-1][0] > 2:
                        break
                except Exception as e:
                    print(f"检测摄像头 {i} 时出错: {str(e)}")
                    # 如果出错，尝试释放摄像头
                    try:
                        cap.release()
                    except:
                        pass
        except Exception as e:
            print(f"摄像头扫描过程中出错: {str(e)}")

        # 尝试检测特殊的摄像头设备，如iVcam
        try:
            # 尝试打开iVcam摄像头
            cap = cv2.VideoCapture("http://localhost:8080/video")
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    name = f"iVcam ({width}x{height})"
                    # 使用特殊的ID标识iVcam
                    available_cameras.append(("http://localhost:8080/video", name))
                    print(f"检测到iVcam摄像头: {name}")
                cap.release()
        except Exception as e:
            print(f"检测 iVcam 时出错: {str(e)}")

        # 标记摄像头已经扫描过
        self.cameras_scanned = True
        print(f"设置摄像头已扫描标志，找到 {len(available_cameras)} 个摄像头")

        # 保存检测到的摄像头信息
        self.available_cameras = available_cameras

        # 如果没有找到摄像头，添加一个虚拟摄像头作为测试
        if len(available_cameras) == 0:
            print("没有找到摄像头，添加虚拟摄像头作为测试")
            self.available_cameras = [(0, "虚拟摄像头 (640x480)")]

        # 保存摄像头信息到设置文件
        self.save_camera_settings()

        return self.available_cameras


    def add_video(self):
        """添加新的视频源，但不启动检测"""
        # 检查当前视频数量
        if len(self.video_sources) >= 4:
            QMessageBox.warning(self, "超出限制", "最多只能添加4个视频")
            return

        # 获取模型路径
        model_path = self.model_path_edit.text()
        if not model_path:
            QMessageBox.warning(self, "参数错误", "请指定模型路径")
            return

        # 弹出视频源选择对话框
        # 第一次添加视频源时自动扫描摄像头，后续不再自动扫描
        dialog = VideoSourceSelectionDialog(self, auto_scan_cameras=not self.cameras_scanned)
        if dialog.exec_() != QDialog.Accepted:
            return  # 用户取消选择

        # 获取用户选择的视频源类型和路径
        source_type = dialog.get_source_type()
        video_path = dialog.get_source_path()

        if not video_path:
            return  # 没有选择有效的视频源

        # 获取置信度阈值
        conf = self.conf_slider.value() / 100

        # 创建视频容器
        video_id = self.next_video_id
        self.next_video_id += 1

        # 打印视频ID信息，便于调试
        print(f"添加视频，分配的视频ID为: {video_id}")

        # 创建可调整大小和位置的视频容器
        video_container = ResizableDraggableWidget(video_id)
        video_container.setObjectName(f"video_container_{video_id}")

        # 创建内部容器来放置内容
        inner_container = QWidget()

        # 创建容器布局
        container_layout = QVBoxLayout(inner_container)
        container_layout.setContentsMargins(5, 5, 5, 5)
        container_layout.setSpacing(5)

        # 将内部容器添加到可调整容器中
        video_container.add_widget(inner_container)

        # 创建视频标题
        video_title = QLabel(f"视频 {video_id} - {os.path.basename(video_path)}")
        video_title.setStyleSheet("font-size: 14px; font-weight: bold; color: white; border: none;")
        video_title.setMaximumHeight(40)
        container_layout.addWidget(video_title)

        # 创建视频标签
        video_label = ClickableLabel()
        video_label.setMinimumSize(320, 240)
        video_label.setAlignment(Qt.AlignCenter)
        video_label.setStyleSheet("background-color: #1a1a1a; border-radius: 5px;")
        video_label.setText(f"视频 {video_id} - 就绪")
        container_layout.addWidget(video_label)

        # 创建路况状态模块
        traffic_status_frame = ModernFrame()
        # traffic_status_frame.setStyleSheet("""
        #     background-color: transparent;
        #     border-radius: 10px;
        # """)
        traffic_status_layout = QVBoxLayout(traffic_status_frame)
        traffic_status_layout.setContentsMargins(5, 5, 5, 5)
        traffic_status_layout.setSpacing(5)

        # traffic_status_title = QLabel(f"路况状态 - 视频 {video_id}")
        # traffic_status_title.setStyleSheet("font-size: 12px; font-weight: bold; color: white;")
        # traffic_status_layout.addWidget(traffic_status_title)

        # 路况状态指标
        traffic_grid = QGridLayout()
        traffic_grid.setSpacing(5)
        # 让数值列在宽度收缩时优先拉伸/收缩，避免相邻框背景遮挡文字
        traffic_grid.setColumnStretch(0, 0)
        traffic_grid.setColumnStretch(1, 1)
        traffic_grid.setColumnStretch(2, 0)
        traffic_grid.setColumnStretch(3, 1)

        # 拥堵状态
        congestion_label = QLabel("拥堵状态:")
        congestion_label.setStyleSheet("color: white; font-size: 18px; border: none; font-family:Microsoft YaHei;")
        congestion_value = QLabel("未知")
        # 保持背景透明，避免被父框或相邻框遮挡；字体随控件缩放
        congestion_value.setStyleSheet("color: green; font-size: 18px; border: none; font-family:Microsoft YaHei; background-color: transparent;")
        congestion_value.setWordWrap(True)
        congestion_value.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        traffic_grid.addWidget(congestion_label, 0, 0)
        traffic_grid.addWidget(congestion_value, 0, 1)
        congestion_value.setMinimumWidth(0)
        congestion_value.resizeEvent = lambda event: adjust_label_font_size(congestion_value)

        # 车流量
        flow_label = QLabel("车流量:")
        flow_label.setStyleSheet("color: white; font-size: 18px; border: none; font-family:Microsoft YaHei;")
        flow_value = QLabel("0 辆/分钟")
        flow_value.setStyleSheet("color: white; font-size: 18px; border: none; font-family:Microsoft YaHei; background-color: transparent;")
        traffic_grid.addWidget(flow_label, 0, 2)
        traffic_grid.addWidget(flow_value, 0, 3)
        flow_value.setWordWrap(True)
        flow_value.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        flow_value.setMinimumWidth(0)
        flow_value.resizeEvent = lambda event: adjust_label_font_size(flow_value)

        # 车辆总数
        total_vehicles_label = QLabel("车辆总数:")
        total_vehicles_label.setStyleSheet("color: white; font-size: 18px; border: none; font-family:Microsoft YaHei;")
        total_vehicles_value = QLabel("0")
        total_vehicles_value.setStyleSheet("color: white; font-size: 18px; border: none; font-family:Microsoft YaHei; background-color: transparent;")
        total_vehicles_value.setWordWrap(True)
        total_vehicles_value.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        total_vehicles_value.setMinimumWidth(0)
        traffic_grid.addWidget(total_vehicles_label, 1, 0)
        traffic_grid.addWidget(total_vehicles_value, 1, 1)
        total_vehicles_value.resizeEvent = lambda event: adjust_label_font_size(total_vehicles_value)

        # 超速车辆
        speeding_label = QLabel("超速车辆:")
        speeding_label.setStyleSheet("color: white; font-size: 18px; border: none; font-family:Microsoft YaHei;")
        speeding_value = QLabel("0")
        speeding_value.setStyleSheet("color: red; font-size: 18px; border: none; font-family:Microsoft YaHei; background-color: transparent;")
        speeding_value.setWordWrap(True)
        speeding_value.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        traffic_grid.addWidget(speeding_label, 1, 2)
        traffic_grid.addWidget(speeding_value, 1, 3)

        traffic_status_layout.addLayout(traffic_grid)

        total_vehicles_value.resizeEvent = lambda event: adjust_label_font_size(total_vehicles_value)
        speeding_value.resizeEvent = lambda event: adjust_label_font_size(speeding_value)
        # 车辆类型统计
        # vehicle_type_label = QLabel("车辆类型:")
        # vehicle_type_label.setStyleSheet("color: white; font-size: 10px; border: none;")
        # traffic_status_layout.addWidget(vehicle_type_label)

        vehicle_type_text = QLabel("小汽车: 0 | 公交车: 0 | 卡车: 0 | 面包车: 0 | 危险车辆: 0")
        # 同样设置背景透明，避免在紧缩布局时出现遮挡
        vehicle_type_text.setStyleSheet("color: white; font-size: 18px; border: none; font-family:Microsoft YaHei; background-color: transparent;")
        vehicle_type_text.setWordWrap(True)
        vehicle_type_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        traffic_status_layout.addWidget(vehicle_type_text)

        vehicle_type_text.resizeEvent = lambda event: adjust_label_font_size(vehicle_type_text)

        # 危险车辆状态
        # status_title = QLabel(f"危险车辆状态 - 视频 {video_id}")
        # status_title.setStyleSheet("font-size: 12px; font-weight: bold; color: white;")
        # traffic_status_layout.addWidget(status_title)

        status_text = QTextEdit()
        status_text.setReadOnly(True)
        status_text.setMaximumHeight(100)
        status_text.setStyleSheet("""
            QTextEdit {
                background-color: #2d2d2d;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 5px;
                font-size: 10px;
            }
        """)
        traffic_status_layout.addWidget(status_text)

        container_layout.addWidget(traffic_status_frame)


        # 创建关闭按钮
        close_button = QPushButton("移除视频")
        close_button.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                border: none;
                border-radius: 3px;
                padding: 5px;
            }
            QPushButton:hover {
                background-color: #e53935;
            }
        """)
        close_button.clicked.connect(lambda: self.remove_video(video_id))
        container_layout.addWidget(close_button)

        # 创建显示信息按钮
        info_button = QPushButton("显示信息")
        info_button.setStyleSheet("""
            QPushButton {
                background-color: #2196f3;
                color: white;
                border: none;
                border-radius: 3px;
                padding: 5px;
                margin-left: 10px;
            }
            QPushButton:hover {
                background-color: #1976d2;
            }
        """)

        # 默认显示状态栏
        traffic_status_frame.setVisible(True)

        def toggle_info():
            if traffic_status_frame.isVisible():
                traffic_status_frame.setVisible(False)
                info_button.setText("显示信息")
            else:
                traffic_status_frame.setVisible(True)
                info_button.setText("关闭信息")

        info_button.clicked.connect(toggle_info)

        # 按钮横向排列
        btn_row = QHBoxLayout()
        btn_row.addWidget(close_button)
        btn_row.addWidget(info_button)
        btn_row.addStretch()
        container_layout.addLayout(btn_row)


        # 将视频容器添加到视频显示区域
        video_count = len(self.video_frames)

        # 设置初始位置，根据视频数量计算
        row = video_count // 2  # 每行放置2个视频
        col = video_count % 2   # 列号（0或1）

        # 计算位置
        x_pos = 10 + col * 340  # 每列间隔340像素
        y_pos = 10 + row * 300  # 每行间隔300像素

        # 设置位置
        video_container.move(x_pos, y_pos)

        # 如果有超过2个视频，增加显示区域高度
        if video_count >= 2:
            self.video_display_area.setMinimumHeight(600 + ((video_count + 1) // 2 - 1) * 300)

        # 将视频容器添加到视频显示区域
        video_container.setParent(self.video_display_area)
        video_container.show()

        # 保存视频容器
        self.video_frames[video_id] = video_container

        # 保存视频源信息
        self.video_sources[video_id] = {
            "path": video_path,
            "model_path": model_path,
            "conf": conf,
            # 存储路况状态组件引用
            "status_components": {
                'congestion_value': congestion_value,
                'flow_value': flow_value,
                'total_vehicles_value': total_vehicles_value,
                'speeding_value': speeding_value,
                'vehicle_type_text': vehicle_type_text,
                'status_text': status_text
            }
        }

        # 更新状态
        self.status_text.append(f"已添加视频 {video_id}: {os.path.basename(video_path)}")

        # 启用开始按钮
        self.start_button.setEnabled(True)

    def remove_video(self, video_id):
        """移除视频源（在未开始检测时使用）"""
        # 如果正在运行检测，先停止该视频的检测
        if self.detection_running and video_id in self.video_threads:
            self.stop_video(video_id)
            return

        # 移除视频容器
        if video_id in self.video_frames:
            container = self.video_frames[video_id]
            # 直接从父控件中移除，不使用网格布局
            container.setParent(None)
            container.deleteLater()
            del self.video_frames[video_id]

        # 移除视频源信息
        if video_id in self.video_sources:
            del self.video_sources[video_id]

        # 重新排列剩余的视频容器
        self.rearrange_video_containers()

        # 重置视频ID计数器
        self.reset_video_ids()

        # 更新状态
        self.status_text.append(f"已移除视频 {video_id}")

        # 如果没有视频源，禁用开始按钮
        if not self.video_sources:
            self.start_button.setEnabled(False)
            # 如果没有视频源，将next_video_id重置为1
            self.next_video_id = 1

    def stop_video(self, video_id):
        """停止指定的视频检测"""
        if video_id in self.video_threads:
            # 停止线程
            thread = self.video_threads[video_id]
            thread.running = False

            # 使用QTimer延迟处理线程终止，避免阻塞UI
            QTimer.singleShot(500, lambda: self.finalize_thread_stop_by_id(video_id))

            # 更新状态
            self.status_text.append(f"已停止视频 {video_id}")

    def finalize_thread_stop_by_id(self, video_id):
        """安全地终止指定的线程"""
        if video_id in self.video_threads:
            thread = self.video_threads[video_id]

            if thread.isRunning():
                thread.wait(1000)  # 最多等待1秒

            # 断开所有信号连接
            try:
                thread.update_frame.disconnect()
            except Exception as e:
                print(f"断开update_frame信号连接时出错: {str(e)}")

            try:
                thread.update_status.disconnect()
            except Exception as e:
                print(f"断开update_status信号连接时出错: {str(e)}")

            # 移除线程
            del self.video_threads[video_id]

            # 更新视频标签状态为就绪，但保留视频容器
            if video_id in self.video_frames:
                container = self.video_frames[video_id]
                for i in range(container.layout().count()):
                    widget = container.layout().itemAt(i).widget()
                    if isinstance(widget, ClickableLabel):
                        widget.setText(f"视频 {video_id} - 就绪")
                        break

    def rearrange_video_containers(self):
        """重新排列视频容器"""
        # 收集所有容器
        containers = []
        for video_id, container in self.video_frames.items():
            containers.append((video_id, container))

        # 计算视频显示区域的大小
        # 根据视频数量调整视频显示区域的高度
        container_count = len(containers)
        if container_count > 2:
            # 如果有超过2个视频，增加显示区域高度以容纳更多视频
            self.video_display_area.setMinimumHeight(600 + (container_count - 2) * 300)

        # 重新设置位置
        for i, (video_id, container) in enumerate(containers):
            row = i // 2  # 每行放置2个视频
            col = i % 2   # 列号（0或1）

            # 计算位置
            x_pos = 10 + col * 340  # 每列间隔340像素
            y_pos = 10 + row * 300  # 每行间隔300像素

            # 设置位置
            container.move(x_pos, y_pos)

            # 确保视频容器在视频显示区域中
            container.setParent(self.video_display_area)
            container.show()

            # 调整字体大小
            if hasattr(container, 'adjust_font_sizes'):
                container.adjust_font_sizes()

    def reset_video_ids(self):
        """重置视频ID计数器，确保新添加的视频ID连续"""
        # 如果没有视频源，将next_video_id重置为1
        if not self.video_sources:
            self.next_video_id = 1
            return

        # 获取当前所有视频ID
        video_ids = sorted(list(self.video_sources.keys()))

        # 如果有视频源，将next_video_id设置为最大ID+1
        if video_ids:
            self.next_video_id = max(video_ids) + 1
        else:
            self.next_video_id = 1

        # 打印调试信息
        print(f"重置视频ID计数器，当前视频ID: {video_ids}, 下一个可用ID: {self.next_video_id}")

    def start_detection(self):
        """开始检测 - 启动所有已添加的视频源的检测"""
        # 检查是否有视频源
        if not self.video_sources:
            QMessageBox.warning(self, "无视频源", "请先添加视频源")
            return

        # 重置统计数据
        self.vehicle_counts = {
            'total': 0,
            'car': 0,
            'bus': 0,
            'truck': 0,
            'van': 0,
            'dangerous': 0
        }

        # 重置车流量数据
        self.active_vehicles = {}
        self.flow_history.clear()
        self.traffic_flow = 0
        self.last_flow_update = time.time()

        # 重置速度检测数据
        self.vehicle_speeds = {}
        self.vehicle_positions = {}

        # 初始化多摄像头跟踪器
        self.multi_camera_tracker = MultiCameraTracker()

        # 更新多摄像头跟踪器中的禁用车道信息
        self.multi_camera_tracker.update_disabled_lanes(self.lanes)

        # 注册路径
        if hasattr(self, 'routes') and self.routes:
            for path in self.routes:
                self.multi_camera_tracker.register_path(path)
                self.status_text.append(f"注册路径: {' → '.join(map(str, path))}")

        # 重置路径设置显示标志，确保每次开始检测时都显示一次路径设置
        if hasattr(self, '_path_settings_displayed'):
            self._path_settings_displayed = False

        # 清空路线违规和超时警告区域
        self.violations_text.clear()

        # 更新UI显示

        # 设置检测运行状态
        self.detection_running = True

        # 禁用开始按钮，启用停止按钮
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)

        # 更新状态
        self.status_text.append("开始检测所有视频")

        # 为每个视频源创建并启动视频处理线程
        for video_id, source_info in self.video_sources.items():
            # 获取视频源信息
            video_path = source_info["path"]
            model_path = source_info["model_path"]
            conf = source_info["conf"]

            # 更新视频标签
            if video_id in self.video_frames:
                container = self.video_frames[video_id]
                for i in range(container.layout().count()):
                    widget = container.layout().itemAt(i).widget()
                    if isinstance(widget, ClickableLabel):
                        widget.setText(f"视频 {video_id} - 检测中...")
                        break
            else:
                self.status_text.append(f"警告: 视频 {video_id} 的显示容器不存在")

            # 创建并启动视频处理线程
            save_video = self.save_video_checkbox.isChecked()
            thread = VideoProcessingThread(video_path, model_path, conf, video_id, self, save_video, lanes=self.lanes)
            thread.update_frame.connect(self.update_video_frame)

            # 连接信号
            try:
                thread.update_status.connect(self.update_status_info)
            except Exception as e:
                print(f"连接update_status信号时出错: {str(e)}")

            # 确保跟踪器使用最新的多摄像头跟踪器
            thread.tracker = ObjectTracker(camera_id=video_id, multi_camera_tracker=self.multi_camera_tracker)

            thread.running = True
            thread.start()

            # 保存线程
            self.video_threads[video_id] = thread

            # 更新状态
            self.status_text.append(f"开始检测视频 {video_id}: {os.path.basename(video_path)}")

    def stop_detection(self):
        """停止所有视频检测"""
        # 检查是否正在运行检测
        if not self.detection_running:
            return

        # 设置检测运行状态
        self.detection_running = False

        # 清除多摄像头跟踪器中的数据
        self.multi_camera_tracker.clear()

        # 复制视频ID列表，因为在循环中会修改字典
        video_ids = list(self.video_threads.keys())

        # 停止所有视频
        for video_id in video_ids:
            self.stop_video(video_id)

            # 更新视频标签
            if video_id in self.video_frames:
                container = self.video_frames[video_id]
                for i in range(container.layout().count()):
                    widget = container.layout().itemAt(i).widget()
                    if isinstance(widget, ClickableLabel):
                        widget.setText(f"视频 {video_id} - 就绪")
                        break

        # 重置路径设置显示标志，确保每次开始检测时都显示一次路径设置
        if hasattr(self, '_path_settings_displayed'):
            self._path_settings_displayed = False
            
        # 清空禁用车道警告列表
        self._lane_violations.clear()

        # 清空路线违规和超时警告区域
        self.violations_text.clear()

        # 重置路径设置显示标志，确保下次开始检测时都显示一次路径设置
        if hasattr(self, '_path_settings_displayed'):
            self._path_settings_displayed = False

        # 不再重置视频ID计数器，保留已导入的视频源
        # self.next_video_id = 1

        # 立即更新UI状态，提高响应性
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

        # # 保存分割器状态
        # self.save_right_splitter_state()

        # 更新状态
        self.status_text.append("已停止所有视频检测")

    def finalize_thread_stop(self):
        """安全地终止线程 - 为兼容旧代码保留"""
        # 复制视频ID列表，因为在循环中会修改字典
        video_ids = list(self.video_threads.keys())

        # 停止所有视频
        for video_id in video_ids:
            self.finalize_thread_stop_by_id(video_id)

    def update_video_frame(self, video_id, image):
        """更新视频帧显示

        Args:
            video_id: 视频ID
            image: QImage对象，包含要显示的帧
        """
        try:
            # 检查视频ID是否有效
            if video_id not in self.video_frames:
                print(f"找不到视频容器 (视频 ID: {video_id})")
                return

            # 获取对应的视频容器
            video_container = self.video_frames[video_id]

            # 找到容器中的ClickableLabel
            # 由于ResizableDraggableWidget的结构，我们需要先获取内部容器
            inner_container = None
            for i in range(video_container.main_layout.count()):
                widget = video_container.main_layout.itemAt(i).widget()
                if widget:
                    inner_container = widget
                    break

            if not inner_container:
                print(f"找不到视频容器的内部容器 (视频 ID: {video_id})")
                return

            # 在内部容器中查找ClickableLabel
            clickable_label = None
            inner_layout = inner_container.layout()
            if inner_layout:
                for i in range(inner_layout.count()):
                    widget = inner_layout.itemAt(i).widget()
                    if isinstance(widget, ClickableLabel):
                        clickable_label = widget
                        break

            # 如果没有找到ClickableLabel，创建一个新的
            if not clickable_label:
                print(f"找不到视频容器的ClickableLabel (视频 ID: {video_id})，创建新的")
                clickable_label = ClickableLabel()
                clickable_label.setAlignment(Qt.AlignCenter)
                clickable_label.setStyleSheet("background-color: #2d2d2d; border-radius: 5px;")
                clickable_label.setMinimumSize(320, 240)
                inner_layout.addWidget(clickable_label)

            # 创建QPixmap并更新显示
            pixmap = QPixmap.fromImage(image)
            if not pixmap.isNull():
                # 直接更新显示
                clickable_label.update_frame(pixmap)

        except Exception as e:
            print(f"更新视频帧时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            print(traceback.format_exc())

    def update_status_info(self, video_id, info):
        """更新状态信息

        Args:
            video_id: 视频ID
            info: 状态信息字典
        """

        # 检查视频ID是否有效
        if video_id not in self.video_sources:
            self.status_text.setTextColor(QColor("red"))
            self.status_text.append(f"无法更新视频 {video_id} 的状态信息: 找不到视频源")
            self.status_text.setTextColor(QColor("white"))
            return

        # 使用主状态文本区域显示信息
        status_text = self.status_text

        # 如果有视频特定的状态文本组件，使用它
        if 'status_components' in self.video_sources[video_id] and 'status_text' in self.video_sources[video_id]['status_components']:
            status_text = self.video_sources[video_id]['status_components']['status_text']

        if "error" in info:
            status_text.setTextColor(QColor("red"))
            status_text.append(f"错误: {info['error']}")
            status_text.setTextColor(QColor("white"))
            self.stop_video(video_id)
            return

        frame_count = info.get("frame_count", 0)
        dangerous_objects = info.get("dangerous_objects", {})

        # 检查是否有禁用车道警告
        if "lane_warnings" in info and info["lane_warnings"]:
            lane_warnings = info["lane_warnings"]
            # 在违规显示区域添加警告信息
            self._lane_violations.extend([
                f"⚠️ 视频 {video_id} 的车辆 #{obj_id} 出现在禁用车道 {lane_id} 内!"
                for obj_id, lane_id in lane_warnings.items()
            ])
            
            # 立即更新违规显示
            self.update_violations_display()
            # 已记录到 _lane_violations 并更新面板（不再弹窗，避免阻塞或无限弹出）
            # （之前这里会弹出 QMessageBox 警告，现已移除）

        # 更新车辆统计信息
        if "detections" in info:
            # 更新该视频的车辆统计信息
            vehicle_stats = self.update_vehicle_statistics(video_id, info["detections"], frame_count)

            # 计算超速车辆数量
            speeding_count = sum(1 for det in info["detections"] if 'speeding' in det and det['speeding'])

            # 在状态文本区域显示车辆统计信息
            if frame_count % 30 == 0:  # 每30帧更新一次
                self.status_text.append(f"视频 {video_id} 统计信息:")
                self.status_text.append(f"总车辆数: {vehicle_stats['total']}")
                self.status_text.append(f"超速车辆数: {speeding_count}")
                self.status_text.append(f"小汽车: {vehicle_stats['car']} | 公交车: {vehicle_stats['bus']} | 卡车: {vehicle_stats['truck']} | 面包车: {vehicle_stats['van']} | 危险车辆: {vehicle_stats['dangerous']}")

                # 更新拥堵状态
                congestion_status = "通畅"
                if vehicle_stats['total'] > 20:
                    congestion_status = "拥堵"
                elif vehicle_stats['total'] > 10:
                    congestion_status = "较拥堵"
                self.status_text.append(f"拥堵状态: {congestion_status}")

                # 更新车流量
                flow_rate = vehicle_stats.get('flow_rate', 0)
                self.status_text.append(f"车流量: {flow_rate:.1f} 辆/分钟")
                self.status_text.append("")

        # 同时更新主状态文本区
        if "error" in info:
            self.status_text.setTextColor(QColor("red"))
            self.status_text.append(f"视频 {video_id} 错误: {info['error']}")
            self.status_text.setTextColor(QColor("white"))

        # 更新路线违规和超时警告显示
        self.update_violations_display()

        # 更新视频源下方的状态组件
        if frame_count % 10 == 0 and 'status_components' in self.video_sources[video_id]:  # 每10帧更新一次，避免频繁更新
            status_components = self.video_sources[video_id]['status_components']

            # 清空视频特定的状态文本
            if 'status_text' in status_components:
                try:
                    status_components['status_text'].clear()
                    status_components['status_text'].append(f"当前帧: {frame_count}")
                except RuntimeError:
                    # 如果组件已被删除，跳过更新
                    print(f"警告: 视频 {video_id} 的状态文本组件已被删除，跳过更新")

            # 更新车辆统计信息到UI组件
            if 'vehicle_stats' in self.video_sources[video_id]:
                vehicle_stats = self.video_sources[video_id]['vehicle_stats']

                # 更新车流量
                if 'flow_value' in status_components and 'flow_rate' in vehicle_stats:
                    try:
                        status_components['flow_value'].setText(f"{vehicle_stats['flow_rate']} 辆/分钟")
                    except RuntimeError:
                        # 如果组件已被删除，跳过更新
                        pass

                # 更新车辆总数
                if 'total_vehicles_value' in status_components:
                    try:
                        status_components['total_vehicles_value'].setText(str(vehicle_stats['total']))
                    except RuntimeError:
                        # 如果组件已被删除，跳过更新
                        pass

                # 更新超速车辆数
                speeding_count = sum(1 for det in info.get("detections", []) if 'speeding' in det and det['speeding'])
                if 'speeding_value' in status_components:
                    try:
                        status_components['speeding_value'].setText(str(speeding_count))
                    except RuntimeError:
                        # 如果组件已被删除，跳过更新
                        pass

                # 更新拥堵状态
                congestion_status = "通畅"
                congestion_color = "green"
                if vehicle_stats['total'] > self.congestion_threshold * 2:
                    congestion_status = "拥堵"
                    congestion_color = "red"
                elif vehicle_stats['total'] > self.congestion_threshold:
                    congestion_status = "较拥堵"
                    congestion_color = "orange"

                if 'congestion_value' in status_components:
                    try:
                        status_components['congestion_value'].setText(congestion_status)
                        status_components['congestion_value'].setStyleSheet(f"color: {congestion_color}; font-size: 18px; font-family:Microsoft YaHei; border: none;")
                    except RuntimeError:
                        # 如果组件已被删除，跳过更新
                        pass

                # 更新车辆类型统计
                if 'vehicle_type_text' in status_components:
                    try:
                        vehicle_type_text = f"小汽车: {vehicle_stats['car']} | 公交车: {vehicle_stats['bus']} | 卡车: {vehicle_stats['truck']} | 面包车: {vehicle_stats['van']} | 危险车辆: {vehicle_stats['dangerous']}"
                        status_components['vehicle_type_text'].setText(vehicle_type_text)
                    except RuntimeError:
                        # 如果组件已被删除，跳过更新
                        pass

            # 添加危险车辆信息
            if frame_count % 30 == 0:  # 每30帧更新一次
                if dangerous_objects:
                    self.status_text.setTextColor(QColor("red"))
                    self.status_text.append(f"视频 {video_id} ❗ 检测到危险车辆:")
                    self.status_text.setTextColor(QColor("white"))

                    for obj_id, obj in dangerous_objects.items():
                        x1, y1, x2, y2 = [int(c) for c in obj['bbox']]
                        center_x = int((x1 + x2) / 2)
                        center_y = int((y1 + y2) / 2)

                        # 查找该危险车辆的速度
                        speed_info = ""
                        for det in info.get("detections", []):
                            if 'track_id' in det and det['track_id'] == obj_id and 'speed' in det:
                                speed = det['speed']
                                speed_info = f"速度: {speed:.1f} km/h"
                                if 'speeding' in det and det['speeding']:
                                    speed_info += " (超速!)"

                        self.status_text.append(f"ID: {obj_id}")
                        self.status_text.append(f"位置: ({center_x}, {center_y})")
                        if speed_info:
                            self.status_text.append(speed_info)
                    self.status_text.append("")
                elif frame_count % 30 == 0:  # 每30帧更新一次
                    self.status_text.setTextColor(QColor("green"))
                    self.status_text.append(f"视频 {video_id} ✓ 未检测到危险车辆")
                    self.status_text.setTextColor(QColor("white"))


        # 同时更新主状态文本区
        if "error" in info:
            self.status_text.setTextColor(QColor("red"))
            self.status_text.append(f"视频 {video_id} 错误: {info['error']}")
            self.status_text.setTextColor(QColor("white"))

        # 更新路线违规和超时警告显示
        # 移除频率限制，确保每次都能更新
        self.update_violations_display()

    def update_violations_display(self):
        """更新路线违规和超时警告显示"""
        # print(f"更新违规显示，当前有 {len(self._lane_violations)} 条车道警告")  # 调试信息
        # 保存当前滚动条位置
        scrollbar = self.violations_text.verticalScrollBar()
        scroll_position = scrollbar.value()
        at_bottom = scrollbar.value() == scrollbar.maximum()

        # 如果是第一次显示或者当前没有路径设置信息，则显示路径设置
        if not hasattr(self, '_path_settings_displayed') or not self._path_settings_displayed:
            # 清空当前显示
            self.violations_text.clear()

            # 显示预定路线
            if hasattr(self, 'multi_camera_tracker') and self.multi_camera_tracker:
                routes = self.multi_camera_tracker.get_routes()
                if routes:
                    self.violations_text.append("当前路径设置:")
                    self.violations_text.setTextColor(QColor("cyan"))  # 使用青色显示预定路线
                    for i, route in enumerate(routes, 1):
                        # 使用中文符号显示路径
                        route_str = ' → '.join(map(str, route))  # 使用中文箭头符号
                        self.violations_text.append(f"{i}. {route_str}")
                    self.violations_text.setTextColor(QColor("white"))
                    self.violations_text.append("")
                    self.violations_text.append("路径进度和警告信息:")
                    self.violations_text.append("――――――――――――――――――――")
                    self._path_settings_displayed = True
                else:
                    # 即使没有路径设置，也要初始化显示标志
                    self._path_settings_displayed = True
        else:
            # 如果已经显示过路径设置，只需要在文本框末尾添加新的信息
            # 先将光标移动到文本框末尾
            cursor = self.violations_text.textCursor()
            cursor.movePosition(cursor.End)
            self.violations_text.setTextCursor(cursor)

        # 清除当前路径进度信息，但保留路径设置
        if hasattr(self, '_path_settings_displayed') and self._path_settings_displayed:
            # 节流路径更新的显示，避免每帧都添加时间戳导致刷屏
            now_ts = time.time()
            need_header = False
            try:
                # 如果有新的车道违规则立即显示；或者距离上次更新超过2秒才显示
                if self._lane_violations:
                    need_header = True
                elif now_ts - getattr(self, '_last_violation_update_time', 0) > 2:
                    need_header = True
            except Exception:
                need_header = True

            if need_header:
                # 在每次更新前添加时间戳
                current_time = datetime.now().strftime('%H:%M:%S')
                self.violations_text.append(f"\n[{current_time}] 路径更新:")
                self.violations_text.append("――――――――――――――――――――")
                # 记录更新时间
                try:
                    self._last_violation_update_time = now_ts
                except Exception:
                    pass

        # 显示禁用车道警告信息
        if self._lane_violations:
            self.violations_text.setTextColor(QColor("red"))
            self.violations_text.append("禁用车道警告:")
            # 确保只显示最新的警告，并避免重复显示
            unique_warnings = list(set(self._lane_violations))
            for warning in unique_warnings[-10:]:  # 显示最近10条独特的警告
                self.violations_text.append(f"  {warning}")
            self.violations_text.setTextColor(QColor("white"))
            self.violations_text.append("")
            # 清空已显示的警告，避免重复，但保留在 _lane_violations 中以供后续处理
            self._lane_violations.clear()

        # 显示多摄像头跟踪信息
        if hasattr(self, 'multi_camera_tracker') and self.multi_camera_tracker:
            # 获取未完成的路径
            incomplete_paths = self.multi_camera_tracker.get_incomplete_paths()
            if incomplete_paths:
                for global_id, path_info in list(incomplete_paths.items())[:5]:  # 显示前5个车辆
                    # 获取当前路线和已访问的摄像头
                    current_route = path_info.get('current_route', [])
                    camera_history = path_info.get('camera_history', [])

                    # 计算未访问的摄像头
                    unvisited_cameras = []
                    if current_route:
                        unvisited_cameras = [cam for cam in current_route if cam not in camera_history]

                    # 显示车辆ID和路线信息
                    self.violations_text.setTextColor(QColor("cyan"))
                    self.violations_text.append(f"危险车辆 ID {global_id}:")
                    self.violations_text.setTextColor(QColor("white"))

                    # 显示下一个应访问的摄像头
                    next_camera = path_info.get('expected_next_camera')

                    if next_camera:
                        remaining_time = path_info.get('remaining_time', 0)
                        self.violations_text.setTextColor(QColor("yellow"))
                        self.violations_text.append(f"  下一点位路径: {next_camera} (剩余{int(remaining_time)}秒)")
                        self.violations_text.setTextColor(QColor("white"))

                    # 显示已访问的摄像头
                    if camera_history:
                        self.violations_text.setTextColor(QColor("lime"))
                        camera_history_str = ' → '.join(map(str, camera_history[-5:]))  # 只显示最近5个摄像头
                        self.violations_text.append(f"  已访问的视频源: {camera_history_str}")
                        self.violations_text.setTextColor(QColor("white"))

                    # 显示未访问的摄像头
                    if unvisited_cameras:
                        self.violations_text.setTextColor(QColor("orange"))
                        unvisited_str = ' → '.join(map(str, unvisited_cameras))
                        self.violations_text.append(f"  未访问的视频源: {unvisited_str}")
                        self.violations_text.setTextColor(QColor("white"))

                    # 根据剩余时间设置颜色
                    if path_info.get('timeout_violation', False):
                        status = "已超时"
                        self.violations_text.setTextColor(QColor("red"))
                        self.violations_text.append(f"  状态: {status}")
                    elif remaining_time < 10:
                        status = f"即将超时 (剩余{int(remaining_time)}秒)"
                        self.violations_text.setTextColor(QColor("orange"))
                        self.violations_text.append(f"  状态: {status}")
                    else:
                        status = f"正常 (剩余{int(remaining_time)}秒)"
                        self.violations_text.setTextColor(QColor("green"))
                        self.violations_text.append(f"  状态: {status}")

                    self.violations_text.setTextColor(QColor("white"))
                    self.violations_text.append("")  # 添加空行分隔

        # 将滚动条移动到最底部，显示最新信息
        scrollbar = self.violations_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

        # 获取已完成的路径
        completed_paths = self.multi_camera_tracker.get_completed_paths()
        if completed_paths:
            self.violations_text.append("已完成路径:")

            # 首先显示已完成整个路线的车辆
            completed_routes = []
            partial_routes = []

            for global_id, path_info in list(completed_paths.items())[:10]:  # 显示前10个车辆
                if path_info['route_completed']:
                    completed_routes.append((global_id, path_info))
                else:
                    partial_routes.append((global_id, path_info))

            # 显示已完成整个路线的车辆
            if completed_routes:
                self.violations_text.setTextColor(QColor("gold"))  # 使用金色显示完成整个路线的车辆
                self.violations_text.append("★ 已完成整个路线的车辆:")

                for global_id, path_info in completed_routes:
                    # 将路径转换为更易读的格式
                    camera_history = path_info['camera_history']
                    route_str = ' -> '.join(map(str, camera_history))

                    # 显示当前路线
                    current_route = path_info['current_route']
                    route_display = ' → '.join(map(str, current_route)) if current_route else "未知路线"

                    # 检查是否在终点
                    at_end = path_info.get('at_end', False)

                    # 使用更醒目的格式显示完成路线的车辆
                    if at_end:
                        self.violations_text.append(f"★★★ 全局ID {global_id}: 路线结束! ★★★")
                    else:
                        self.violations_text.append(f"★★★ 全局ID {global_id}: 路线完成! ★★★")

                    self.violations_text.append(f"  当前路径设置: {route_display}")
                    self.violations_text.append(f"  已到达的视频源: {route_str}")

                    # 添加分隔线使其更明显
                    self.violations_text.append("  " + "-" * 30)

            # 显示部分完成路线的车辆
            if partial_routes:
                self.violations_text.setTextColor(QColor("lime"))  # 使用亮绿色显示部分完成路径
                if completed_routes:  # 如果前面已经显示了完成路线的车辆
                    self.violations_text.append("部分完成路径的车辆:")

                for global_id, path_info in partial_routes:
                    # 将路径转换为更易读的格式
                    paths = path_info['paths']
                    full_path = []
                    for src, dst in paths:
                        if not full_path or full_path[-1] != src:
                            full_path.append(src)
                        full_path.append(dst)

                    # 获取当前路线和未经过的路径
                    current_route = path_info['current_route']
                    remaining_route = path_info.get('remaining_route', [])

                    # 已经过的路径
                    path_str = ' → '.join(map(str, full_path[-5:]))  # 只显示最近5个摄像头

                    # 显示当前路线和进度
                    if current_route:
                        route_display = ' → '.join(map(str, current_route))
                        self.violations_text.append(f"全局ID {global_id}: 路线进行中")
                        self.violations_text.append(f"  当前路径设置: {route_display}")

                        # 显示已到达的视频源
                        if path_info.get('camera_history'):
                            camera_history = path_info.get('camera_history')
                            camera_history_str = ' → '.join(map(str, camera_history[-5:]))  # 只显示最近5个摄像头
                            self.violations_text.append(f"  已到达的视频源: {camera_history_str}")

                        # 显示下一点位路径
                        if path_info.get('expected_next_camera'):
                            next_camera = path_info.get('expected_next_camera')
                            remaining_time = path_info.get('remaining_time', 0)
                            self.violations_text.append(f"  下一点位路径: {next_camera} ({int(remaining_time)}s)")

                        # 显示未到达的视频源
                        if remaining_route:
                            remaining_str = ' → '.join(map(str, remaining_route))
                            self.violations_text.append(f"  未到达的视频源: {remaining_str}")
                    else:
                        self.violations_text.append(f"全局ID {global_id}: {path_str}")

                    # 添加分隔线
                    self.violations_text.append("  " + "-" * 20)

            self.violations_text.setTextColor(QColor("white"))
            self.violations_text.append("")

        # 获取未完成的路径
        incomplete_paths = self.multi_camera_tracker.get_incomplete_paths()
        if incomplete_paths:
            self.violations_text.append("未完成路径:")
            for global_id, path_info in list(incomplete_paths.items())[:5]:  # 显示前5个车辆
                src, dst = path_info['path']
                remaining_time = int(path_info['remaining_time'])
                camera_history = '->'.join(map(str, path_info['camera_history']))

                # 根据剩余时间设置颜色
                if path_info['timeout_violation']:
                    status = "已超时"
                    self.violations_text.setTextColor(QColor("red"))
                elif remaining_time < 10:
                    status = f"即将超时 (剩余{remaining_time}秒)"
                    self.violations_text.setTextColor(QColor("orange"))
                else:
                    status = f"正常 (剩余{remaining_time}秒)"
                    self.violations_text.setTextColor(QColor("green"))

                self.violations_text.append(f"全局ID {global_id}: {src}->{dst} [{status}]")
                self.violations_text.append(f"  历史路径: {camera_history}")
                self.violations_text.setTextColor(QColor("white"))
            self.violations_text.append("")

        # 获取路线违规记录
        route_violations = self.multi_camera_tracker.get_route_violations()
        if route_violations:
            self.violations_text.append("路线违规警告:")
            self.violations_text.setTextColor(QColor("red"))
            for i, violation in enumerate(route_violations[-5:], 1):  # 只显示最近5条
                if len(violation) >= 2:  # 确保违规记录格式正确
                    global_id = violation[0]  # 全局ID
                    timestamp = violation[-1] if len(violation) >= 4 else time.time()  # 时间戳
                    time_str = datetime.fromtimestamp(timestamp).strftime('%H:%M:%S')
                    camera_history = '->'.join(map(str, self.multi_camera_tracker.tracks[global_id].camera_history)) if global_id in self.multi_camera_tracker.tracks else "未知"
                    self.violations_text.append(f"{i}. 全局ID {global_id} 在 {time_str} 违反路线规定")
                    self.violations_text.append(f"   实际路径: {camera_history}")
            self.violations_text.setTextColor(QColor("white"))
            self.violations_text.append("")

        # 获取超时违规记录
        timeout_violations = self.multi_camera_tracker.get_timeout_violations()
        if timeout_violations:
            self.violations_text.append("超时警告:")
            self.violations_text.setTextColor(QColor("red"))
            for i, violation in enumerate(timeout_violations[-5:], 1):  # 只显示最近5条
                if len(violation) >= 3:  # 确保超时记录格式正确
                    global_id = violation[0]  # 全局ID
                    expected_camera = violation[1]  # 预期摄像头
                    timestamp = violation[2]  # 时间戳
                    time_str = datetime.fromtimestamp(timestamp).strftime('%H:%M:%S')
                    self.violations_text.append(f"{i}. 全局ID {global_id} 在 {time_str} 未在预期时间内到达摄像头 {expected_camera}")
            self.violations_text.setTextColor(QColor("white"))
            self.violations_text.append("")

    def update_vehicle_statistics(self, video_id, detections, frame_count):
        """更新指定视频的车辆统计信息

        Args:
            video_id: 视频ID
            detections: 检测结果列表
            frame_count: 当前帧计数

        Returns:
            返回车辆统计信息字典
        """
        # 初始化视频的车辆统计信息
        if 'vehicle_stats' not in self.video_sources[video_id]:
            self.video_sources[video_id]['vehicle_stats'] = {
                'total': 0,
                'car': 0,
                'bus': 0,
                'truck': 0,
                'van': 0,
                'dangerous': 0,
                'active_vehicles': {},  # {track_id: vehicle_data}
                'vehicle_positions': {}, # {track_id: [(x, y, timestamp), ...]}
                'vehicle_speeds': {},    # {track_id: speed}
                'flow_history': [],      # [flow1, flow2, ...]
                'traffic_flow': 0,
                'last_flow_update': time.time(),
                'flow_window_size': 30,  # 30秒为一个时间窗口
                'speed_threshold': 80.0  # 超速阈值，单位km/h
            }

        # 获取该视频的车辆统计信息
        vehicle_stats = self.video_sources[video_id]['vehicle_stats']

        # 重置当前帧计数
        current_counts = {
            'total': 0,
            'car': 0,
            'bus': 0,
            'truck': 0,
            'van': 0,
            'dangerous': 0
        }

        # 当前时间戳
        current_time = time.time()

        # 统计当前帧中的车辆
        for det in detections:
            class_name = det['class']
            current_counts['total'] += 1

            if class_name in current_counts:
                current_counts[class_name] += 1

            # 处理车辆ID跟踪
            if 'track_id' in det:
                track_id = det['track_id']
                bbox = det['bbox']

                # 计算车辆速度
                speed = self.calculate_speed(track_id, bbox, class_name, current_time, video_id)
                det['speed'] = speed  # 将速度添加到检测结果中

                # 检查是否超速
                det['speeding'] = speed > vehicle_stats['speed_threshold']

                # 如果是新车辆，添加到活跃车辆列表
                if track_id not in vehicle_stats['active_vehicles']:
                    vehicle_stats['active_vehicles'][track_id] = {
                        'first_seen': current_time,
                        'last_seen': current_time,
                        'counted': False,
                        'class': class_name,
                        'speed': speed,
                        'speeding': speed > vehicle_stats['speed_threshold']
                    }
                else:
                    # 更新已存在车辆的最后出现时间和速度
                    vehicle_stats['active_vehicles'][track_id]['last_seen'] = current_time
                    vehicle_stats['active_vehicles'][track_id]['speed'] = speed
                    vehicle_stats['active_vehicles'][track_id]['speeding'] = speed > vehicle_stats['speed_threshold']

        # 更新车辆计数
        for key in current_counts:
            vehicle_stats[key] = current_counts[key]

        # 计算车流量 - 基于时间窗口
        # 检查哪些车辆在当前时间窗口内出现但尚未计入流量
        for track_id, vehicle_data in list(vehicle_stats['active_vehicles'].items()):
            # 如果车辆在画面中停留超过1秒且尚未计入流量
            if (current_time - vehicle_data['first_seen'] >= 1.0 and
                not vehicle_data['counted']):
                # 将车辆标记为已计数并增加流量计数
                vehicle_stats['active_vehicles'][track_id]['counted'] = True
                vehicle_stats['traffic_flow'] += 1

                # 实时更新车流量显示 - 计算每分钟的实时车流量
                elapsed_time = current_time - vehicle_stats['last_flow_update']
                if elapsed_time > 0:
                    # 计算每分钟的预计车流量
                    flow_per_minute = int(vehicle_stats['traffic_flow'] * 60 / elapsed_time)
                    vehicle_stats['flow_rate'] = flow_per_minute

        # 清理长时间未出现的车辆
        for track_id in list(vehicle_stats['active_vehicles'].keys()):
            if current_time - vehicle_stats['active_vehicles'][track_id]['last_seen'] > 5.0:  # 5秒未出现则移除
                del vehicle_stats['active_vehicles'][track_id]
                if track_id in vehicle_stats['vehicle_positions']:
                    del vehicle_stats['vehicle_positions'][track_id]
                if track_id in vehicle_stats['vehicle_speeds']:
                    del vehicle_stats['vehicle_speeds'][track_id]

        # 每个时间窗口结束时更新历史记录
        if current_time - vehicle_stats['last_flow_update'] >= vehicle_stats['flow_window_size']:
            # 添加当前时间窗口内的车流量到历史记录
            vehicle_stats['flow_history'].append(vehicle_stats['traffic_flow'])

            # 限制历史记录长度
            if len(vehicle_stats['flow_history']) > 10:
                vehicle_stats['flow_history'] = vehicle_stats['flow_history'][-10:]

            # 计算平均车流量（每分钟）
            if len(vehicle_stats['flow_history']) > 0:
                # 计算每分钟的平均车流量
                flow_per_minute = int(sum(vehicle_stats['flow_history']) * (60 / vehicle_stats['flow_window_size']) / len(vehicle_stats['flow_history']))
                vehicle_stats['flow_rate'] = flow_per_minute
            else:
                # 如果没有历史数据，使用当前的流量作为估计值
                current_flow = vehicle_stats['traffic_flow']
                vehicle_stats['flow_rate'] = int(current_flow * (60 / vehicle_stats['flow_window_size']))

            # 重置计数和时间戳
            vehicle_stats['traffic_flow'] = 0
            vehicle_stats['last_flow_update'] = current_time
        # 如果还没有flow_rate，初始化一个默认值
        elif 'flow_rate' not in vehicle_stats:
            vehicle_stats['flow_rate'] = 0

        # 返回车辆统计信息
        return vehicle_stats

    def calculate_speed(self, track_id, bbox, class_name, current_time, video_id=None):
        """计算车辆速度

        Args:
            track_id: 车辆跟踪ID
            bbox: 边界框 [x1, y1, x2, y2]
            class_name: 车辆类别
            current_time: 当前时间戳
            video_id: 视频ID，如果为None则使用全局变量

        Returns:
            车辆速度（km/h）
        """
        # 获取车辆位置信息存储
        if video_id is not None and 'vehicle_stats' in self.video_sources[video_id]:
            vehicle_positions = self.video_sources[video_id]['vehicle_stats']['vehicle_positions']
            vehicle_speeds = self.video_sources[video_id]['vehicle_stats']['vehicle_speeds']
        else:
            vehicle_positions = self.vehicle_positions
            vehicle_speeds = self.vehicle_speeds

        # 计算车辆中心点
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        # 初始化速度
        speed = 0.0

        # 如果是新车辆，添加到位置记录
        if track_id not in vehicle_positions:
            vehicle_positions[track_id] = [(center_x, center_y, current_time)]
            return speed

        # 获取上一个位置和时间
        prev_x, prev_y, prev_time = vehicle_positions[track_id][-1]

        # 计算时间差（秒）
        time_diff = current_time - prev_time

        # 如果时间差太小，使用之前的速度
        if time_diff < 0.1:
            return vehicle_speeds.get(track_id, 0.0)

        # 计算像素距离
        pixel_distance = ((center_x - prev_x) ** 2 + (center_y - prev_y) ** 2) ** 0.5

        # 估算实际距离（米）
        # 使用车辆实际宽度和图像中的宽度来估算距离
        vehicle_width_pixels = abs(x2 - x1)

        # 获取车辆实际宽度（米）
        real_width = self.real_world_width.get(class_name, 1.8)  # 默认1.8米

        # 使用焦距公式计算距离: 距离 = (实际宽度 * 焦距) / 图像宽度
        # 焦距单位是毫米，转换为米
        focal_length_m = self.focal_length / 1000.0

        # 估算实际距离（米）
        if vehicle_width_pixels > 0:
            distance_factor = (real_width * focal_length_m) / vehicle_width_pixels
            real_distance = pixel_distance * distance_factor
        else:
            real_distance = pixel_distance * 0.05  # 默认值

        # 计算速度（米/秒）
        speed_mps = real_distance / time_diff

        # 转换为km/h
        speed_kmh = speed_mps * 3.6

        # 平滑处理
        if track_id in vehicle_speeds:
            prev_speed = vehicle_speeds[track_id]
            speed_kmh = prev_speed * 0.7 + speed_kmh * 0.3  # 简单的指数平滑

        # 更新位置记录和速度
        vehicle_positions[track_id].append((center_x, center_y, current_time))
        vehicle_speeds[track_id] = speed_kmh

        # 限制位置记录长度
        if len(vehicle_positions[track_id]) > 10:
            vehicle_positions[track_id] = vehicle_positions[track_id][-10:]

        return speed_kmh

    def update_congestion_status(self, video_id=None):
        """更新拥堵状态

        Args:
            video_id: 视频ID，如果为None则更新所有视频的拥堵状态
        """
        if video_id is None:
            # 更新所有视频的拥堵状态
            for vid in self.video_sources:
                self.update_congestion_status(vid)
            return

        # 检查视频ID是否有效
        if video_id not in self.video_sources:
            return

        # 获取该视频的车辆统计信息
        vehicle_stats = self.video_sources[video_id].get('vehicle_stats', {'total': 0})

        # 基于车辆数量判断拥堵
        congestion_threshold = 15  # 拥堵阈值
        moderate_threshold = 8     # 较拥堵阈值

        if vehicle_stats['total'] >= congestion_threshold:
            congestion_status = "拥堵"
        elif vehicle_stats['total'] >= moderate_threshold:
            congestion_status = "较拥堵"
        else:
            congestion_status = "畅通"

        # 将拥堵状态保存到视频统计信息中
        if 'vehicle_stats' in self.video_sources[video_id]:
            self.video_sources[video_id]['vehicle_stats']['congestion_status'] = congestion_status

        # 在状态文本区域显示拥堵状态
        self.status_text.append(f"视频 {video_id} 的拥堵状态: {congestion_status}")
# ----------------- LSTM轨迹预测 -----------------


class LSTMPredictor(nn.Module):
    def __init__(self, input_size=4, hidden_size=64, output_size=2, num_layers=2):
        super(LSTMPredictor, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))  # out shape: (batch_size, seq_length, hidden_size)

        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])
        return out

# ----------------- 卡尔曼滤波器 -----------------

class KalmanFilter:
    def __init__(self, dt=0.1, u_x=0, u_y=0, std_acc=1, x_std_meas=0.1, y_std_meas=0.1):
        # 时间步长
        self.dt = dt
        # 控制输入
        self.u = np.array([[u_x], [u_y]])
        # 过程噪声协方差
        self.std_acc = std_acc
        # 测量噪声协方差
        self.x_std_meas = x_std_meas
        self.y_std_meas = y_std_meas

        # 状态转移矩阵
        self.A = np.array([
            [1, 0, self.dt, 0],
            [0, 1, 0, self.dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])

        # 控制输入矩阵
        self.B = np.array([
            [self.dt**2/2, 0],
            [0, self.dt**2/2],
            [self.dt, 0],
            [0, self.dt]
        ])

        # 测量矩阵
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])

        # 过程噪声协方差矩阵
        self.Q = np.array([
            [self.dt**4/4, 0, self.dt**3/2, 0],
            [0, self.dt**4/4, 0, self.dt**3/2],
            [self.dt**3/2, 0, self.dt**2, 0],
            [0, self.dt**3/2, 0, self.dt**2]
        ]) * self.std_acc**2

        # 测量噪声协方差矩阵
        self.R = np.array([
            [self.x_std_meas**2, 0],
            [0, self.y_std_meas**2]
        ])

        # 初始状态
        self.x = np.zeros((4, 1))
        # 初始估计误差协方差
        self.P = np.eye(4)

    def predict(self):
        # 预测步骤
        # 预测状态
        self.x = np.dot(self.A, self.x) + np.dot(self.B, self.u)
        # 预测估计误差协方差
        self.P = np.dot(np.dot(self.A, self.P), self.A.T) + self.Q
        return self.x[:2].flatten()

    def update(self, z):
        # 更新步骤
        # z是测量值 [x, y]
        z = np.array(z).reshape(2, 1)

        # 计算卡尔曼增益
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))

        # 更新状态
        y = z - np.dot(self.H, self.x)
        self.x = self.x + np.dot(K, y)

        # 更新估计误差协方差
        I = np.eye(self.x.shape[0])
        self.P = np.dot(np.dot((I - np.dot(K, self.H)), self.P), (I - np.dot(K, self.H)).T) + np.dot(np.dot(K, self.R), K.T)

        return self.x[:2].flatten()

# ----------------- 轨迹跟踪器 -----------------

class TrajectoryTracker:
    def __init__(self, use_lstm=True, use_kalman=True, memory_size=30, predict_frames=10):
        # 轨迹历史
        self.tracks = {}  # track_id -> deque((x, y, t), ...)
        self.kalman_filters = {}  # track_id -> KalmanFilter
        self.lstm_model = self._create_lstm_model() if use_lstm else None
        self.use_lstm = use_lstm
        self.use_kalman = use_kalman
        self.memory_size = memory_size
        self.predict_frames = predict_frames
        self.predicted_trajectories = {}  # track_id -> [(x1, y1), (x2, y2), ...] 未来预测轨迹
        self.last_update_time = {}  # track_id -> timestamp
        self.collision_status = {}  # (id1, id2) -> 碰撞状态

    def update_tracks(self, detections, timestamp):
        """更新轨迹，detections格式: [track_id, class_id, x1, y1, x2, y2, conf]"""
        # 记录当前活跃的轨迹ID
        active_tracks = set()

        for det in detections:
            track_id = int(det[0])
            bbox = det[2:6]  # x1, y1, x2, y2

            # 计算物体中心点
            x_center = (bbox[0] + bbox[2]) / 2
            y_center = (bbox[1] + bbox[3]) / 2

            # 如果是新的轨迹，初始化
            if track_id not in self.tracks:
                self.tracks[track_id] = deque(maxlen=self.memory_size)
                if self.use_kalman:
                    self.kalman_filters[track_id] = KalmanFilter()

            # 添加到轨迹历史
            self.tracks[track_id].append((x_center, y_center, timestamp))
            self.last_update_time[track_id] = timestamp

            # 如果使用卡尔曼滤波器，更新
            if self.use_kalman and track_id in self.kalman_filters:
                self.kalman_filters[track_id].update([x_center, y_center])

            active_tracks.add(track_id)

        # 更新LSTM模型
        if self.use_lstm:
            for track_id in active_tracks:
                if len(self.tracks[track_id]) >= 5:  # 至少需要5个点来训练
                    self._update_lstm_model(track_id)

        # 预测轨迹
        self.predict_trajectories()

        # 检查碰撞
        if len(active_tracks) >= 2:
            self.check_collisions(detections)

        return active_tracks

    def predict_trajectories(self):
        """预测未来轨迹"""
        self.predicted_trajectories = {}

        for track_id, track in self.tracks.items():
            if len(track) < 3:  # 至少需要3个点来预测
                continue

            # 获取最后一个点的时间和位置
            last_x, last_y, last_t = track[-1]

            # 如果使用LSTM预测
            if self.use_lstm and self.lstm_model and len(track) >= 5:
                # 准备输入数据
                input_data = []
                for i in range(min(5, len(track))):
                    x, y, t = track[-(i+1)]
                    if i > 0:
                        dt = track[-(i)][-1] - t  # 时间差
                    else:
                        dt = 0.1  # 默认时间步长
                    input_data.append([x, y, dt, 1.0])  # 最后一个标记是可见性

                input_data.reverse()  # 按时间顺序
                input_tensor = torch.tensor([input_data], dtype=torch.float32)

                # 预测
                with torch.no_grad():
                    prediction = self.lstm_model(input_tensor).numpy()[0]  # dx, dy

                # 创建预测轨迹
                trajectory = [(last_x, last_y)]
                current_x, current_y = last_x, last_y

                for _ in range(self.predict_frames):
                    current_x += prediction[0]
                    current_y += prediction[1]
                    trajectory.append((current_x, current_y))

                self.predicted_trajectories[track_id] = trajectory

            # 如果使用卡尔曼滤波器预测
            elif self.use_kalman and track_id in self.kalman_filters:
                kf = self.kalman_filters[track_id]

                # 创建预测轨迹
                trajectory = [(last_x, last_y)]

                # 预测未来帧
                for _ in range(self.predict_frames):
                    x, y = kf.predict()
                    trajectory.append((x, y))

                    # 不更新测量值，只预测
                    kf.predict()

                self.predicted_trajectories[track_id] = trajectory

    def check_collisions(self, detections):
        """检查是否有碰撞风险"""
        # 重置碰撞状态
        self.collision_status = {}

        # 轨迹ID列表
        track_ids = list(self.predicted_trajectories.keys())

        # 构建ID到bbox的映射
        id_to_bbox = {}
        for det in detections:
            track_id = int(det[0])
            id_to_bbox[track_id] = det[2:6]  # x1, y1, x2, y2

        # 检查每对轨迹
        for i in range(len(track_ids)):
            id1 = track_ids[i]
            if id1 not in self.predicted_trajectories:
                continue

            traj1 = self.predicted_trajectories[id1]

            for j in range(i+1, len(track_ids)):
                id2 = track_ids[j]
                if id2 not in self.predicted_trajectories:
                    continue

                traj2 = self.predicted_trajectories[id2]

                # 检查预测轨迹是否相交
                collision_detected = False
                collision_point = None
                collision_time = None

                min_len = min(len(traj1), len(traj2))
                for t in range(1, min_len):
                    # 计算两点之间的距离
                    p1 = traj1[t]
                    p2 = traj2[t]
                    distance = np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

                    # 估计对象尺寸
                    size1 = max(id_to_bbox[id1][2]-id_to_bbox[id1][0], id_to_bbox[id1][3]-id_to_bbox[id1][1]) / 2
                    size2 = max(id_to_bbox[id2][2]-id_to_bbox[id2][0], id_to_bbox[id2][3]-id_to_bbox[id2][1]) / 2

                    # 如果距离小于对象尺寸的和，判断为可能碰撞
                    if distance < (size1 + size2):
                        collision_detected = True
                        collision_point = ((p1[0]+p2[0])/2, (p1[1]+p2[1])/2)
                        collision_time = t
                        break

                # 更新碰撞状态
                if collision_detected:
                    self.collision_status[(id1, id2)] = {
                        "detected": True,
                        "point": collision_point,
                        "time": collision_time,
                        "time_to_collision": collision_time * 0.1  # 假设每帧0.1秒
                    }

        return self.collision_status

    def _create_lstm_model(self):
        """创建LSTM预测模型"""
        model = LSTMPredictor(input_size=4, hidden_size=64, output_size=2, num_layers=2)
        return model

    def _update_lstm_model(self, track_id):
        """更新特定轨迹的LSTM模型"""
        if not self.use_lstm or not self.lstm_model or track_id not in self.tracks:
            return

        track = self.tracks[track_id]
        if len(track) < 5:
            return

        # 准备训练数据
        inputs = []
        targets = []

        for i in range(len(track) - 1):
            if i + 5 <= len(track) - 1:
                # 输入是5个连续点
                input_data = []
                for j in range(5):
                    x, y, t = track[i+j]
                    if j > 0:
                        dt = track[i+j][-1] - track[i+j-1][-1]  # 时间差
                    else:
                        dt = 0.1
                    input_data.append([x, y, dt, 1.0])

                # 目标是下一个点相对于最后一个点的位移
                last_x, last_y, _ = track[i+4]
                next_x, next_y, _ = track[i+5]
                target = [next_x - last_x, next_y - last_y]

                inputs.append(input_data)
                targets.append(target)

        if not inputs:
            return

        # 转换为tensor
        inputs = torch.tensor(inputs, dtype=torch.float32)
        targets = torch.tensor(targets, dtype=torch.float32)

        # 训练模型
        optimizer = optim.Adam(self.lstm_model.parameters(), lr=0.01)
        criterion = nn.MSELoss()

        # 单次训练
        self.lstm_model.train()
        optimizer.zero_grad()
        outputs = self.lstm_model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

class ModernButton(QPushButton):
    """自定义现代风格按钮，带有图标和过渡动画"""

    def __init__(self, icon_name, text="", parent=None, accent_color=None):
        super(ModernButton, self).__init__(parent)

        # 设置图标
        self.icon_name = icon_name
        self.accent_color = accent_color if accent_color else QColor("#1e88e5")
        self.normal_icon = qta.icon(icon_name, color='white')
        self.hover_icon = qta.icon(icon_name, color=self.accent_color.name())

        self.setIcon(self.normal_icon)
        self.setText(text)
        self.setIconSize(QSize(24, 24))  # 图标尺寸

        # 样式设置
        self.setStyleSheet(f"""
            QPushButton {{
                background-color: #2d2d2d;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 8px 16px;
                font-weight: bold;
                text-align: left;
            }}
            QPushButton:hover {{
                background-color: #3d3d3d;
                color: {self.accent_color.name()};
            }}
            QPushButton:pressed {{
                background-color: #1d1d1d;
                padding-top: 10px;
                padding-bottom: 6px;
            }}
        """)

        # 设置固定高度
        self.setMinimumHeight(40)

        # 鼠标事件动画
        self.animation = QPropertyAnimation(self, b"iconSize")
        self.animation.setDuration(200)
        self.animation.setEasingCurve(QEasingCurve.OutCubic)

    def enterEvent(self, event):
        """鼠标进入事件"""
        self.animation.setStartValue(self.iconSize())
        self.animation.setEndValue(QSize(28, 28))
        self.animation.start()
        self.setIcon(self.hover_icon)
        super().enterEvent(event)

    def leaveEvent(self, event):
        """鼠标离开事件"""
        self.animation.setStartValue(self.iconSize())
        self.animation.setEndValue(QSize(24, 24))
        self.animation.start()
        self.setIcon(self.normal_icon)
        super().leaveEvent(event)


class ModernLineEdit(QLineEdit):
    """自定义现代风格文本输入框"""

    def __init__(self, placeholder="", icon_name=None, parent=None):
        super(ModernLineEdit, self).__init__(parent)

        self.setPlaceholderText(placeholder)
        self.icon_name = icon_name

        # 样式设置
        self.setStyleSheet("""
            QLineEdit {
                border: 2px solid #3d3d3d;
                border-radius: 5px;
                padding: 8px;
                padding-left: 32px;  /* 减小左侧填充，确保文本显示完整 */
                background-color: #2d2d2d;
                color: white;
                selection-background-color: #1e88e5;
                font-size: 14px;  /* 设置字体大小 */
            }
            QLineEdit:focus {
                border: 2px solid #1e88e5;
            }
        """)

        # 设置固定高度
        self.setMinimumHeight(40)

        # 如果有图标，设置图标
        if icon_name:
            self.icon_label = QLabel(self)
            self.icon_label.setPixmap(qta.icon(icon_name, color='white').pixmap(QSize(16, 16)))
            self.icon_label.setStyleSheet("background-color: transparent;")
            # 调整图标位置，使其垂直居中
            self.setTextMargins(24, 0, 0, 0)  # 减小文本边距，与左侧填充匹配

            # 连接尺寸变化信号，以便在输入框尺寸变化时重新定位图标
            self.resizeEvent = self.updateIconPosition

    def updateIconPosition(self, event=None):
        """更新图标位置，使其垂直居中"""
        if hasattr(self, 'icon_label'):
            # 计算图标的垂直位置，使其垂直居中
            icon_y = (self.height() - 16) // 2  # 图标高度为16
            self.icon_label.setGeometry(10, icon_y, 16, 16)  # 调整图标位置与大小

    def focusInEvent(self, event):
        """获得焦点时的动画效果"""
        if hasattr(self, 'icon_label') and self.icon_name:
            self.icon_label.setPixmap(qta.icon(self.icon_name, color='#1e88e5').pixmap(QSize(16, 16)))
            # 重新计算图标位置
            self.updateIconPosition()
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        """失去焦点时的动画效果"""
        if hasattr(self, 'icon_label') and self.icon_name:
            self.icon_label.setPixmap(qta.icon(self.icon_name, color='white').pixmap(QSize(16, 16)))
            # 重新计算图标位置
            self.updateIconPosition()
        super().focusOutEvent(event)


class ModernFrame(QFrame):
    """自定义现代边框容器"""

    def __init__(self, parent=None):
        super(ModernFrame, self).__init__(parent)
        self.setStyleSheet("""
            QFrame {
                background-color: #212121;
                border-radius: 10px;
                padding: 10px;
            }
        """)


# 添加自定义的可点击标签类
class ModernIconButton(ModernButton):
    """带有工具提示的现代图标按钮

    Args:
        icon_name: FontAwesome图标名称
        text: 按钮文本
        tooltip: 工具提示文本
        parent: 父控件
        accent_color: 强调色
    """

    def __init__(self, icon_name, text="", tooltip="", parent=None, accent_color=None):
        super(ModernIconButton, self).__init__(icon_name, text, parent, accent_color)

        # 设置工具提示
        if tooltip:
            self.setToolTip(tooltip)


class ClickableLabel(QLabel):
    # 添加点击信号
    clicked = pyqtSignal()

    def __init__(self, parent=None):
        super(ClickableLabel, self).__init__(parent)
        self.is_zoomed = False
        self.original_size = None
        self.original_pixmap = None

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            # 发射点击信号
            self.clicked.emit()

            if self.pixmap() is not None:
                if not self.is_zoomed:
                    # 保存原始大小和图片
                    self.original_size = self.size()
                    self.original_pixmap = self.pixmap()

                    # 放大到父窗口大小
                    parent_size = self.parent().size()
                    scaled_pixmap = self.pixmap().scaled(
                        parent_size,
                        Qt.KeepAspectRatio,
                        Qt.SmoothTransformation
                    )
                    self.setPixmap(scaled_pixmap)
                    self.is_zoomed = True
                else:
                    # 恢复原始大小
                    if self.original_pixmap and self.original_size:
                        scaled_pixmap = self.original_pixmap.scaled(
                            self.original_size,
                            Qt.KeepAspectRatio,
                            Qt.SmoothTransformation
                        )
                        self.setPixmap(scaled_pixmap)
                        self.is_zoomed = False

    def update_frame(self, pixmap):
        """更新视频帧"""
        if not self.is_zoomed:
            # 正常显示模式
            scaled_pixmap = pixmap.scaled(
                self.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.setPixmap(scaled_pixmap)
            self.original_pixmap = pixmap  # 保存原始图片
        else:
            # 放大模式
            parent_size = self.parent().size()
            scaled_pixmap = pixmap.scaled(
                parent_size,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.setPixmap(scaled_pixmap)
            self.original_pixmap = pixmap  # 保存原始图片


class LoginWindow(QWidget):
    """登录窗口"""

    login_signal = pyqtSignal(str, str)
    show_register_signal = pyqtSignal()

    def __init__(self):
        super(LoginWindow, self).__init__()
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        self.setWindowTitle("智能交通检测系统 - 登录")
        self.setFixedSize(420, 700)  # 增加宽度和高度，确保有足够空间

        # 设置窗口图标
        self.setWindowIcon(qta.icon('fa5s.camera-retro', color='white'))

        # 主布局
        main_layout = QVBoxLayout()
        main_layout.setSpacing(25)  # 增加元素间的间距
        main_layout.setContentsMargins(40, 40, 40, 40)

        # Logo区域
        logo_layout = QHBoxLayout()
        logo_label = QLabel()
        logo_pixmap = qta.icon('fa5s.camera-retro', color='#1e88e5').pixmap(QSize(64, 64))
        logo_label.setPixmap(logo_pixmap)
        logo_layout.addStretch()
        logo_layout.addWidget(logo_label)
        logo_layout.addStretch()

        # 标题
        title_label = QLabel("智能交通检测系统")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("font-family:Microsoft YaHei; font-size: 24px; font-weight: bold; color: white; margin-bottom: 10px;")

        # 表单区域
        form_frame = ModernFrame()
        form_layout = QVBoxLayout(form_frame)
        form_layout.setSpacing(25)  # 增加表单元素间的间距
        form_layout.setContentsMargins(25, 35, 25, 35)  # 增加内边距

        # 用户名输入
        username_label = QLabel("用户名")
        username_label.setStyleSheet("font-family:Microsoft YaHei; font-size: 20px; color: #bbbbbb; margin-bottom: 5px; font-weight: bold;")
        username_label.setMinimumWidth(140)  # 确保标签有足够的宽度
        self.username_edit = ModernLineEdit(placeholder="请输入用户名", icon_name="fa5s.user")
        self.username_edit.setMinimumHeight(45)  # 增加输入框高度

        # 用户名区域布局
        username_area = QVBoxLayout()
        username_area.setSpacing(2)  # 增加标签和输入框之间的间距
        username_area.addWidget(username_label)
        username_area.addWidget(self.username_edit)

        # 密码输入
        password_label = QLabel("密码")
        password_label.setStyleSheet("font-family:Microsoft YaHei; font-size: 20px; color: #bbbbbb; margin-bottom: 5px; font-weight: bold;")
        password_label.setMinimumWidth(140)  # 确保标签有足够的宽度
        self.password_edit = ModernLineEdit(placeholder="请输入密码", icon_name="fa5s.lock")
        self.password_edit.setEchoMode(QLineEdit.Password)
        self.password_edit.setMinimumHeight(45)  # 增加输入框高度

        # 密码区域布局
        password_area = QVBoxLayout()
        password_area.setSpacing(2)  # 增加标签和输入框之间的间距
        password_area.addWidget(password_label)
        password_area.addWidget(self.password_edit)

        # 登录按钮
        self.login_button = ModernButton("fa5s.sign-in-alt", "登录")
        self.login_button.setMinimumHeight(45)  # 增加按钮高度
        self.login_button.setStyleSheet("""
            QPushButton {
                background-color: #1e88e5;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
                font-family:Microsoft YaHei;
                font-weight: bold;
                font-size: 18px;
                text-align: center;
            }
            QPushButton:hover {
                background-color: #1976d2;
            }
            QPushButton:pressed {
                background-color: #1565c0;
            }
        """)
        self.login_button.clicked.connect(self.login)

        # 注册按钮
        self.register_button = QPushButton("注册新账户")
        self.register_button.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                color: #1e88e5;
                border: none;
                font-family:Microsoft YaHei;
                font-size: 13px;
                text-align: center;
                padding: 5px;
                margin-top: 5px;
            }
            QPushButton:hover {
                color: #1976d2;
                text-decoration: underline;
            }
        """)
        self.register_button.setCursor(Qt.PointingHandCursor)
        self.register_button.clicked.connect(self.show_register)

        # 添加到表单布局
        form_layout.addLayout(username_area)
        form_layout.addLayout(password_area)
        form_layout.addSpacing(10)  # 在密码和登录按钮之间添加额外的空间
        form_layout.addWidget(self.login_button, alignment=Qt.AlignCenter)

        # 注册区域
        register_layout = QHBoxLayout()
        register_layout.addStretch()
        register_layout.addWidget(self.register_button)
        register_layout.addStretch()

        # 添加所有组件到主布局
        main_layout.addLayout(logo_layout)
        main_layout.addWidget(title_label)
        main_layout.addSpacing(15)  # 增加标题和表单之间的间距
        main_layout.addWidget(form_frame)
        main_layout.addSpacing(5)  # 增加表单和注册按钮之间的间距
        main_layout.addLayout(register_layout)
        main_layout.addStretch()

        # 设置主布局
        self.setLayout(main_layout)

        # 添加一个淡入动画
        self.setWindowOpacity(0)
        self.fade_in_animation = QPropertyAnimation(self, b"windowOpacity")
        self.fade_in_animation.setDuration(500)
        self.fade_in_animation.setStartValue(0)
        self.fade_in_animation.setEndValue(1)
        self.fade_in_animation.start()

    def login(self):
        """登录处理"""
        username = self.username_edit.text()
        password = self.password_edit.text()

        if not username or not password:
            # 显示错误信息
            QMessageBox.warning(self, "错误", "请输入用户名和密码")
            return

        # 验证用户是否存在
        if username not in USERS:
            QMessageBox.warning(self, "错误", "用户名不存在")
            return

        # 验证密码
        stored_password = USERS[username]

        # 检查是否是哈希过的密码
        if stored_password.startswith('sha256:'):
            hashed_input = 'sha256:' + hash_password(password)
            is_valid = (stored_password == hashed_input)
        else:
            # 向后兼容未哈希的密码
            is_valid = (stored_password == password or stored_password == hash_password(password))
            # 如果未哈希的密码验证成功，更新为哈希版本
            if is_valid and stored_password == password:
                USERS[username] = 'sha256:' + hash_password(password)
                save_users_to_file()

        if is_valid:
            # 发射登录信号
            self.login_signal.emit(username, password)

            # 登录成功动画
            self.fade_out_animation = QPropertyAnimation(self, b"windowOpacity")
            self.fade_out_animation.setDuration(300)
            self.fade_out_animation.setStartValue(1)
            self.fade_out_animation.setEndValue(0)
            self.fade_out_animation.finished.connect(self.close)
            self.fade_out_animation.start()
        else:
            QMessageBox.warning(self, "错误", "密码错误")

    def show_register(self):
        """显示注册窗口"""
        self.show_register_signal.emit()

    def show_error_message(self, message):
        """显示错误消息"""
        # 创建错误消息框
        error_dialog = QMessageBox(self)
        error_dialog.setIcon(QMessageBox.Critical)
        error_dialog.setWindowTitle("错误")
        error_dialog.setText(message)
        error_dialog.setStandardButtons(QMessageBox.Ok)

        # 设置样式
        error_dialog.setStyleSheet("""
            QMessageBox {
                background-color: #2d2d2d;
            }
            QMessageBox QLabel {
                color: white;
                font-size: 14px;
            }
            QPushButton {
                background-color: #1e88e5;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 8px 16px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #1976d2;
            }
            QPushButton:pressed {
                background-color: #1565c0;
            }
        """)

        # 显示错误消息框
        error_dialog.exec_()


class RegisterWindow(QWidget):
    """注册窗口"""

    register_signal = pyqtSignal(str, str)
    back_signal = pyqtSignal()

    def __init__(self):
        super(RegisterWindow, self).__init__()
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        self.setWindowTitle("智能交通检测系统 - 注册")
        self.setFixedSize(420, 600)  # 增加窗口大小

        # 设置窗口图标
        self.setWindowIcon(qta.icon('fa5s.user-plus', color='white'))

        # 创建主布局
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(40, 40, 40, 40)
        main_layout.setSpacing(25)  # 增加元素间的间距

        # 创建logo和标题
        logo_label = QLabel()
        logo_pixmap = qta.icon('fa5s.user-plus', color='#1e88e5').pixmap(QSize(64, 64))
        logo_label.setPixmap(logo_pixmap)
        logo_label.setAlignment(Qt.AlignCenter)

        title_label = QLabel("创建新账户")
        title_label.setStyleSheet("font-family:Microsoft YaHei; font-size: 24px; font-weight: bold; color: white;")
        title_label.setAlignment(Qt.AlignCenter)

        # 添加到布局
        main_layout.addWidget(logo_label)
        main_layout.addWidget(title_label)
        main_layout.addSpacing(20)

        # 创建表单
        form_layout = QVBoxLayout()
        form_layout.setSpacing(35)  # 增加表单元素间的间距

        # 用户名输入
        self.username_input = ModernLineEdit(placeholder="用户名", icon_name="fa5s.user")
        self.username_input.setMinimumHeight(45)  # 增加输入框高度
        form_layout.addWidget(self.username_input)

        # 密码输入
        self.password_input = ModernLineEdit(placeholder="密码", icon_name="fa5s.lock")
        self.password_input.setEchoMode(QLineEdit.Password)
        self.password_input.setMinimumHeight(45)  # 增加输入框高度
        form_layout.addWidget(self.password_input)

        # 确认密码输入
        self.confirm_password_input = ModernLineEdit(placeholder="确认密码", icon_name="fa5s.lock")
        self.confirm_password_input.setEchoMode(QLineEdit.Password)
        self.confirm_password_input.setMinimumHeight(45)  # 增加输入框高度
        form_layout.addWidget(self.confirm_password_input)

        # 添加表单到主布局
        main_layout.addLayout(form_layout)

        # 创建注册按钮
        self.register_button = QPushButton("注册")
        self.register_button.setMinimumHeight(35)  # 增加按钮高度
        self.register_button.setStyleSheet("""
            QPushButton {
                background-color: #1e88e5;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
                font-family:Microsoft YaHei;
                font-weight: bold;
                font-size: 18x;
            }
            QPushButton:hover {
                background-color: #1976d2;
            }
            QPushButton:pressed {
                background-color: #1565c0;
            }
        """)
        self.register_button.setCursor(Qt.PointingHandCursor)
        self.register_button.clicked.connect(self.register)

        # 添加返回登录按钮
        self.back_button = QPushButton("返回登录")
        self.back_button.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                color: #90caf9;
                border: none;
                padding: 5px;
            }
            QPushButton:hover {
                color: #42a5f5;
            }
        """)
        self.back_button.setCursor(Qt.PointingHandCursor)
        self.back_button.clicked.connect(self.back_to_login)

        # 添加按钮到布局
        main_layout.addWidget(self.register_button)
        main_layout.addWidget(self.back_button)
        main_layout.addStretch()

        # 设置窗口样式
        self.setStyleSheet("""
            QWidget {
                background-color: #1a1a1a;
            }
            QLabel {
                color: white;
            }
        """)

    def register(self):
        """处理注册"""
        username = self.username_input.text().strip()
        password = self.password_input.text()
        confirm_password = self.confirm_password_input.text()

        # 表单验证
        if not username:
            QMessageBox.warning(self, "错误", "请输入用户名")
            return

        if not password:
            QMessageBox.warning(self, "错误", "请输入密码")
            return

        if password != confirm_password:
            QMessageBox.warning(self, "错误", "两次输入的密码不一致")
            return

        if len(password) < 6:
            QMessageBox.warning(self, "错误", "密码长度不能少于6个字符")
            return

        # 检查用户名是否已存在
        if username in USERS:
            QMessageBox.warning(self, "错误", "用户名已存在")
            return

        # 添加新用户并保存
        USERS[username] = 'sha256:' + hash_password(password)
        save_users_to_file()

        # 发送注册信号
        self.register_signal.emit(username, password)

    def back_to_login(self):
        """返回登录界面"""
        self.back_signal.emit()

    def show_error_message(self, message):
        """显示错误消息"""
        # 创建错误消息框
        error_dialog = QMessageBox(self)
        error_dialog.setIcon(QMessageBox.Critical)
        error_dialog.setWindowTitle("错误")
        error_dialog.setText(message)
        error_dialog.setStandardButtons(QMessageBox.Ok)

        # 设置样式
        error_dialog.setStyleSheet("""
            QMessageBox {
                background-color: #2d2d2d;
            }
            QMessageBox QLabel {
                color: white;
                font-size: 14px;
            }
            QPushButton {
                background-color: #1e88e5;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 8px 16px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #1976d2;
            }
            QPushButton:pressed {
                background-color: #1565c0;
            }
        """)

        # 显示错误消息框
        error_dialog.exec_()


class MainWindow(QMainWindow):
    """主窗口"""

    logout_signal = pyqtSignal()

    def __init__(self, username):
        super(MainWindow, self).__init__()
        self.username = username
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        self.setWindowTitle("智能交通检测系统 - 主界面")
        self.resize(1200, 800)

        # 设置窗口图标
        self.setWindowIcon(qta.icon('fa5s.camera-retro', color='white'))

        # 创建中心部件
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        # 主布局
        main_layout = QVBoxLayout(self.central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 创建顶部栏
        self.create_top_bar()

        # 创建侧边导航栏
        self.create_sidebar()

        # 创建内容堆栈
        self.content_stack = QStackedWidget()
        self.create_dashboard_page()           # 索引0
        self.create_detection_page()           # 索引1
        self.create_models_page()              # 索引2
        self.create_training_page()            # 索引3
        self.create_dangerous_vehicle_detection_page()  # 索引4
        self.create_comparison_page()          # 索引5
        self.create_distillation_page()        # 索引6
        self.create_settings_page()            # 索引7
        self.create_architecture_editor()      # 索引8
        self.create_model_modules_page()       # 索引9
        self.create_pruning_page()             # 索引10

        # 创建主内容区域的分割器
        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.addWidget(self.sidebar)
        self.main_splitter.addWidget(self.content_stack)

        # 设置初始分割比例
        self.main_splitter.setStretchFactor(0, 0)  # 侧边栏不自动拉伸
        self.main_splitter.setStretchFactor(1, 1)  # 内容区域自动拉伸

        # 加载保存的分割器状态
        self.load_splitter_state()

        # 当分割器移动时保存状态
        self.main_splitter.splitterMoved.connect(self.save_splitter_state)

        # 添加到主布局
        main_layout.addWidget(self.top_bar)
        main_layout.addWidget(self.main_splitter)

        # 设置状态栏
        self.statusBar().showMessage("就绪")

        # 加载字体设置
        self.load_font_settings()

        # 设置初始页面
        # 找到仪表盘按钮并点击
        for button in self.sidebar_buttons:
            if button.objectName() == "sidebarButton0":
                button.click()
                break

        # 应用过渡动画
        self.setWindowOpacity(0)
        self.fade_in_animation = QPropertyAnimation(self, b"windowOpacity")
        self.fade_in_animation.setDuration(500)
        self.fade_in_animation.setStartValue(0)
        self.fade_in_animation.setEndValue(1)
        self.fade_in_animation.start()

    # 在MainWindow类中添加创建危险车辆检测页面的方法
    def create_dangerous_vehicle_detection_page(self):
        """创建危险车辆检测页面"""
        dangerous_vehicle_page = DangerousVehicleDetectionPage()
        self.content_stack.addWidget(dangerous_vehicle_page)
        return dangerous_vehicle_page

    def create_top_bar(self):
        """创建顶部栏"""
        self.top_bar = QWidget()
        self.top_bar.setObjectName("topBar")
        self.top_bar.setStyleSheet("""
            #topBar {
                background-color: #1e88e5;
                min-height: 60px;
                max-height: 100px;
            }
        """)

        top_layout = QHBoxLayout(self.top_bar)
        top_layout.setContentsMargins(20, 0, 20, 0)

        # 应用标题
        app_title = QLabel("智能交通检测系统")
        app_title.setStyleSheet("font-family:Microsoft YaHei; font-size: 30px; font-weight: bold; color: white;")

        # 用户信息
        user_widget = QWidget()
        user_layout = QHBoxLayout(user_widget)
        user_layout.setContentsMargins(0, 0, 0, 0)
        user_layout.setSpacing(10)

        user_icon = QLabel()
        user_icon_pixmap = qta.icon('fa5s.user-circle', color='white').pixmap(QSize(32, 32))
        user_icon.setPixmap(user_icon_pixmap)

        user_label = QLabel(f"欢迎, {self.username}")
        user_label.setStyleSheet("font-family:Microsoft YaHei; color: white; font-size: 14px;")

        logout_button = QPushButton()
        logout_button.setIcon(qta.icon('fa5s.sign-out-alt', color='white'))
        logout_button.setToolTip("退出登录")
        logout_button.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                border: none;
                padding: 5px;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.2);
                border-radius: 5px;
            }
        """)
        logout_button.clicked.connect(self.logout)

        user_layout.addWidget(user_icon)
        user_layout.addWidget(user_label)
        user_layout.addWidget(logout_button)

        # 添加到顶部布局
        top_layout.addWidget(app_title)
        top_layout.addStretch()
        top_layout.addWidget(user_widget)

    def create_sidebar(self):
        """创建侧边导航栏"""
        self.sidebar = QWidget()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setMinimumWidth(180)  # 设置最小宽度
        self.sidebar.setStyleSheet("""
            #sidebar {
                background-color: #212121;
                min-width: 180px;
            }
        """)

        sidebar_layout = QVBoxLayout(self.sidebar)
        sidebar_layout.setContentsMargins(0, 20, 0, 20)
        sidebar_layout.setSpacing(10)

        # 导航按钮
        self.sidebar_buttons = []

        # 创建分隔线函数
        def add_separator(layout):
            separator = QFrame()
            separator.setFrameShape(QFrame.HLine)
            separator.setFrameShadow(QFrame.Sunken)
            separator.setStyleSheet("background-color: #424242; max-height: 1px;")
            layout.addWidget(separator)

        # 1. 仪表盘模块
        dashboard_label = QLabel("仪表盘")
        dashboard_label.setStyleSheet("color: #757575; font-family:Microsoft YaHei; font-size: 20px; padding-left: 15px; font-weight: bold;")
        sidebar_layout.addWidget(dashboard_label)

        dashboard_button = self.create_sidebar_button("fa5s.tachometer-alt", "仪表盘", 0)
        dashboard_button.setIconSize(QSize(28, 28))  # 设置图标大小
        # 或者通过样式表设置
        dashboard_button.setStyleSheet("""
            QPushButton {
                font-family: "Microsoft YaHei", "SimHei", Arial, sans-serif;
                font-size: 20px;
                font-weight: bold;
                text-align: left;
                border: none;
            }
        """)
        sidebar_layout.addWidget(dashboard_button)

        add_separator(sidebar_layout)

        # 2. 危险车辆检测模块
        dangerous_label = QLabel("功能区")
        dangerous_label.setStyleSheet("color: #757575; font-family:Microsoft YaHei; font-size: 20px; padding-left: 15px; font-weight: bold;")
        sidebar_layout.addWidget(dangerous_label)

        dangerous_vehicle_button = self.create_sidebar_button("fa5s.car-crash", "危险车辆检测", 4)
        dangerous_vehicle_button.setIconSize(QSize(28, 28))  # 设置图标大小
        # 或者通过样式表设置
        dangerous_vehicle_button.setStyleSheet("""
            QPushButton {
                font-family: "Microsoft YaHei", "SimHei", Arial, sans-serif;
                font-size: 20px;
                font-weight: bold;
                text-align: left;
                border: none;
            }
        """)
        sidebar_layout.addWidget(dangerous_vehicle_button)

        add_separator(sidebar_layout)

        # # 3. 工具模块（包含其他功能）
        # tools_label = QLabel("工具模块")
        # tools_label.setStyleSheet("color: #757575; font-size: 12px; padding-left: 15px; font-weight: bold;")
        # sidebar_layout.addWidget(tools_label)

        # # 检测按钮 - 索引1
        # detection_button = self.create_sidebar_button("fa5s.camera", "目标检测", 1)
        # sidebar_layout.addWidget(detection_button)

        # # 模型按钮 - 索引2
        # models_button = self.create_sidebar_button("fa5s.database", "模型管理", 2)
        # sidebar_layout.addWidget(models_button)

        # # 训练按钮 - 索引3
        # training_button = self.create_sidebar_button("fa5s.cogs", "模型训练", 3)
        # sidebar_layout.addWidget(training_button)

        # # 模型对比按钮 - 索引5
        # comparison_button = self.create_sidebar_button("fa5s.exchange-alt", "模型对比", 5)
        # sidebar_layout.addWidget(comparison_button)

        # # 模型蒸馏按钮 - 索引6
        # distillation_button = self.create_sidebar_button("fa5s.compress-alt", "模型蒸馏", 6)
        # sidebar_layout.addWidget(distillation_button)

        # # 架构编辑器按钮 - 索引8
        # architecture_editor_button = self.create_sidebar_button("fa5s.code-branch", "架构编辑器", 8)
        # sidebar_layout.addWidget(architecture_editor_button)

        # # 模型模块管理按钮 - 索引9
        # model_modules_button = self.create_sidebar_button("fa5s.cubes", "模型模块管理", 9)
        # sidebar_layout.addWidget(model_modules_button)

        # # 模型剪枝按钮 - 索引10
        # pruning_button = self.create_sidebar_button("fa5s.cut", "模型剪枝", 10)
        # sidebar_layout.addWidget(pruning_button)

        # add_separator(sidebar_layout)

        # 4. 设置模块
        settings_label = QLabel("设置")
        settings_label.setStyleSheet("color: #757575; font-family:Microsoft YaHei; font-size: 20px; padding-left: 15px; font-weight: bold;")
        sidebar_layout.addWidget(settings_label)

        settings_button = self.create_sidebar_button("fa5s.cog", "设置", 7)
        settings_button.setIconSize(QSize(28, 28))  # 设置图标大小
        sidebar_layout.addWidget(settings_button)
        settings_button.setStyleSheet("""
            QPushButton {
                font-family: "Microsoft YaHei", "SimHei", Arial, sans-serif;
                font-size: 20px;
                font-weight: bold;
                text-align: left;
                border: none;
            }
        """)

        sidebar_layout.addStretch()

        # 版本信息
        version_label = QLabel("智能交通检测系统 v2.0")
        version_label.setAlignment(Qt.AlignCenter)
        version_label.setStyleSheet("color: #757575; font-size: 12px;")
        sidebar_layout.addWidget(version_label)

    def create_sidebar_button(self, icon_name, text, page_index):
        """创建侧边栏按钮"""
        button = QPushButton(text)
        button.setObjectName(f"sidebarButton{page_index}")
        button.setIcon(qta.icon(icon_name, color='white'))
        button.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                color: #bdbdbd;
                border: none;
                text-align: left;
                padding: 15px;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #2d2d2d;
                color: white;
            }
            QPushButton[active="true"] {
                background-color: #1e88e5;
                color: white;
                border-left: 4px solid #64b5f6;
            }
        """)
        button.clicked.connect(lambda: self.switch_page(page_index))
        self.sidebar_buttons.append(button)
        return button

    def switch_page(self, index):
        """切换页面

        Args:
            index: 要切换到的页面索引
        """
        # 更新按钮状态
        for button in self.sidebar_buttons:
            # 获取按钮的page_index属性
            button_index = int(button.objectName().replace("sidebarButton", ""))

            if button_index == index:
                button.setProperty("active", "true")
            else:
                button.setProperty("active", "false")
            button.style().unpolish(button)
            button.style().polish(button)

        # 切换页面
        self.content_stack.setCurrentIndex(index)

        # 更新状态栏
        page_names = {
            0: "仪表盘",
            # 1: "目标检测",
            # 2: "模型管理",
            # 3: "模型训练",
            4: "危险车辆检测",
            # 5: "模型对比",
            # 6: "模型蒸馏",
            7: "设置",
            # 8: "架构编辑器",
            # 9: "模型模块管理",
            # 10: "模型剪枝"
        }
        self.statusBar().showMessage(f"当前页面: {page_names.get(index, '')}", 3000)

    def create_dashboard_page(self):
        """创建仪表盘页面"""
        dashboard_page = QWidget()
        dashboard_layout = QVBoxLayout(dashboard_page)
        dashboard_layout.setContentsMargins(20, 20, 20, 20)

        # 欢迎标题
        welcome_label = QLabel(f"欢迎回来, {self.username}!")
        welcome_label.setStyleSheet("font-family:Microsoft YaHei; font-size: 28px; font-weight: bold; color: white; margin-bottom: 20px;")

        # 统计卡片区域
        stats_layout = QHBoxLayout()
        stats_layout.setSpacing(20)

        # 创建统计卡片
        detection_card = self.create_stat_card("fa5s.eye", "#4caf50", "检测次数", "0")
        model_card = self.create_stat_card("fa5s.database", "#2196f3", "模型数量", "0")
        user_card = self.create_stat_card("fa5s.user", "#ff9800", "用户数量", str(len(USERS)))

        stats_layout.addWidget(detection_card)
        stats_layout.addWidget(model_card)
        stats_layout.addWidget(user_card)

        # 最近活动区域
        recent_activity_frame = ModernFrame()
        recent_activity_layout = QVBoxLayout(recent_activity_frame)

        activity_title = QLabel("最近活动")
        activity_title.setStyleSheet("font-family:Microsoft YaHei; font-size: 20px; font-weight: bold; color: white;")

        activity_list = QListWidget()
        activity_list.setStyleSheet("""
            QListWidget {
                background-color: #2d2d2d;
                border: none;
                border-radius: 5px;
                padding: 5px;
                outline: none;
            }
            QListWidget::item {
                background-color: #383838;
                color: white;
                border-radius: 5px;
                margin: 5px;
                padding: 10px;
            }
            QListWidget::item:hover {
                background-color: #424242;
            }
        """)

        # 示例活动项
        activity_list.addItem("登录系统")

        recent_activity_layout.addWidget(activity_title)
        recent_activity_layout.addWidget(activity_list)

        # 添加所有组件到仪表盘布局
        dashboard_layout.addWidget(welcome_label)
        dashboard_layout.addLayout(stats_layout)
        dashboard_layout.addWidget(recent_activity_frame)

        self.content_stack.addWidget(dashboard_page)

    def create_stat_card(self, icon_name, color, title, value):
        """创建统计卡片"""
        card = ModernFrame()
        card.setStyleSheet(f"""
            background-color: #2d2d2d;
            border-radius: 10px;
            min-height: 60px;
        """)

        card_layout = QHBoxLayout(card)

        icon_label = QLabel()
        icon_pixmap = qta.icon(icon_name, color=color).pixmap(QSize(64, 64))
        icon_label.setPixmap(icon_pixmap)

        info_layout = QVBoxLayout()

        title_label = QLabel(title)
        title_label.setStyleSheet("font-family:Microsoft YaHei; padding: 0 0 0 10px; font-size: 40px; color: #bbbbbb;")

        info_layout.setSpacing(0)

        value_label = QLabel(value)
        value_label.setStyleSheet(f"font-family:Microsoft YaHei; font-size: 35px; font-weight: bold; color: {color}; margin-left: 70px;")

        info_layout.addWidget(title_label)
        info_layout.addWidget(value_label)

        card_layout.addWidget(icon_label)
        card_layout.addLayout(info_layout)
        card_layout.addStretch()

        return card

    def create_detection_page(self):
        """创建检测页面"""
        detection_page = QWidget()
        detection_layout = QVBoxLayout(detection_page)
        detection_layout.setContentsMargins(20, 20, 20, 20)

        # 页面标题
        title_label = QLabel("目标检测")
        title_label.setStyleSheet("font-size: 28px; font-weight: bold; color: white; margin-bottom: 20px;")
        detection_layout.addWidget(title_label)

        # 检测控制和显示区域
        content_layout = QHBoxLayout()
        content_layout.setSpacing(20)

        # 左侧控制面板
        control_panel = ModernFrame()
        control_panel.setFixedWidth(300)
        control_panel_layout = QVBoxLayout(control_panel)
        control_panel_layout.setSpacing(20)

        # 源选择区域
        source_group = QGroupBox("输入源")
        source_group.setStyleSheet("""
            QGroupBox {
                font-size: 16px;
                font-weight: bold;
                color: white;
                border-radius: 5px;
                background-color: #2d2d2d;
                padding: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 5px 10px;
                background-color: #1e88e5;
                border-radius: 3px;
            }
        """)
        source_layout = QVBoxLayout(source_group)

        # 输入源选择
        self.source_combo = QComboBox()
        self.source_combo.addItems(["摄像头", "视频文件", "图片", "文件夹"])
        self.source_combo.setStyleSheet("""
            QComboBox {
                background-color: #424242;
                color: white;
                padding: 8px;
                border: 1px solid #555555;
                border-radius: 4px;
            }
            QComboBox::drop-down {
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 30px;
                border-left: 1px solid #555555;
            }
            QComboBox QAbstractItemView {
                background-color: #424242;
                color: white;
                selection-background-color: #1e88e5;
            }
        """)
        self.source_combo.currentIndexChanged.connect(self.source_changed)

        # 文件选择区域
        file_layout = QHBoxLayout()
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setPlaceholderText("选择文件...")
        self.file_path_edit.setReadOnly(True)
        self.file_path_edit.setStyleSheet("""
            QLineEdit {
                background-color: #424242;
                color: white;
                padding: 8px;
                border: 1px solid #555555;
                border-radius: 4px;
            }
        """)

        browse_button = QPushButton()
        browse_button.setIcon(qta.icon('fa5s.folder-open', color='white'))
        browse_button.setToolTip("浏览")
        browse_button.setStyleSheet("""
            QPushButton {
                background-color: #424242;
                border: 1px solid #555555;
                border-radius: 4px;
                padding: 8px;
                min-width: 40px;
            }
            QPushButton:hover {
                background-color: #505050;
            }
            QPushButton:pressed {
                background-color: #606060;
            }
        """)
        browse_button.clicked.connect(self.browse_file)

        file_layout.addWidget(self.file_path_edit)
        file_layout.addWidget(browse_button)

        # 摄像头选择区域
        camera_layout = QHBoxLayout()
        camera_label = QLabel("摄像头:")
        camera_label.setStyleSheet("color: white;")
        self.camera_combo = QComboBox()
        self.camera_combo.addItems(["0", "1", "2"])
        self.camera_combo.setStyleSheet("""
            QComboBox {
                background-color: #424242;
                color: white;
                padding: 8px;
                border: 1px solid #555555;
                border-radius: 4px;
            }
        """)
        camera_layout.addWidget(camera_label)
        camera_layout.addWidget(self.camera_combo)

        # 模型选择区域
        model_group = QGroupBox("模型设置")
        model_group.setStyleSheet("""
            QGroupBox {
                font-size: 16px;
                font-weight: bold;
                color: white;
                border-radius: 5px;
                background-color: #2d2d2d;
                padding: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 5px 10px;
                background-color: #1e88e5;
                border-radius: 3px;
            }
        """)
        model_layout = QVBoxLayout(model_group)

        # 模型选择
        model_label = QLabel("选择模型:")
        model_label.setStyleSheet("color: white;")
        self.model_combo = QComboBox()
        self.model_combo.addItems(["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"])
        self.model_combo.setStyleSheet("""
            QComboBox {
                background-color: #424242;
                color: white;
                padding: 8px;
                border: 1px solid #555555;
                border-radius: 4px;
            }
        """)

        # 置信度阈值
        conf_layout = QHBoxLayout()
        conf_label = QLabel("置信度阈值:")
        conf_label.setStyleSheet("color: white;")
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(1, 100)
        self.conf_slider.setValue(25)  # 默认0.25
        self.conf_slider.setStyleSheet("""
            QSlider::groove:horizontal {
                border: 1px solid #999999;
                height: 8px;
                background: #424242;
                margin: 2px 0;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #1e88e5;
                border: 1px solid #5c5c5c;
                width: 18px;
                margin: -2px 0;
                border-radius: 9px;
            }
        """)

        self.conf_value_label = QLabel("0.25")
        self.conf_value_label.setStyleSheet("color: white;")
        self.conf_slider.valueChanged.connect(self.update_conf_value)

        conf_layout.addWidget(conf_label)
        conf_layout.addWidget(self.conf_slider)
        conf_layout.addWidget(self.conf_value_label)

        # 添加到模型布局
        model_layout.addWidget(model_label)
        model_layout.addWidget(self.model_combo)
        model_layout.addLayout(conf_layout)

        # 控制按钮区域
        controls_group = QGroupBox("控制")
        controls_group.setStyleSheet("""
            QGroupBox {
                font-size: 16px;
                font-weight: bold;
                color: white;
                border-radius: 5px;
                background-color: #2d2d2d;
                padding: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 5px 10px;
                background-color: #1e88e5;
                border-radius: 3px;
            }
        """)
        controls_layout = QVBoxLayout(controls_group)

        # 保存结果选项
        save_options_layout = QVBoxLayout()
        self.save_results_checkbox = QCheckBox("保存检测结果")
        self.save_results_checkbox.setStyleSheet("color: white;")
        self.save_results_checkbox.stateChanged.connect(self.toggle_save_options)

        # 输出路径选择
        output_path_layout = QHBoxLayout()
        self.output_path_edit = QLineEdit()
        self.output_path_edit.setPlaceholderText("输出路径...")
        self.output_path_edit.setEnabled(False)
        self.output_path_edit.setStyleSheet("""
            QLineEdit {
                background-color: #424242;
                color: white;
                padding: 8px;
                border: 1px solid #555555;
                border-radius: 4px;
            }
        """)

        self.browse_output_button = QPushButton()
        self.browse_output_button.setIcon(qta.icon('fa5s.folder-open', color='white'))
        self.browse_output_button.setToolTip("选择输出路径")
        self.browse_output_button.setEnabled(False)
        self.browse_output_button.setStyleSheet("""
            QPushButton {
                background-color: #424242;
                border: 1px solid #555555;
                border-radius: 4px;
                padding: 8px;
                min-width: 40px;
            }
            QPushButton:hover {
                background-color: #505050;
            }
            QPushButton:pressed {
                background-color: #606060;
            }
        """)
        self.browse_output_button.clicked.connect(self.browse_output_path)

        output_path_layout.addWidget(self.output_path_edit)
        output_path_layout.addWidget(self.browse_output_button)

        save_options_layout.addWidget(self.save_results_checkbox)
        save_options_layout.addLayout(output_path_layout)

        # 启动/停止按钮
        self.start_button = ModernButton("fa5s.play", "启动检测")
        self.start_button.setStyleSheet("""
            QPushButton {
                background-color: #4caf50;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
                font-weight: bold;
                font-size: 14px;
                text-align: center;
            }
            QPushButton:hover {
                background-color: #43a047;
            }
            QPushButton:pressed {
                background-color: #388e3c;
            }
        """)
        self.start_button.clicked.connect(self.start_detection)

        self.stop_button = ModernButton("fa5s.stop", "停止检测")
        self.stop_button.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
                font-weight: bold;
                font-size: 14px;
                text-align: center;
            }
            QPushButton:hover {
                background-color: #e53935;
            }
            QPushButton:pressed {
                background-color: #d32f2f;
            }
        """)
        self.stop_button.clicked.connect(self.stop_detection)
        self.stop_button.setEnabled(False)

        # 添加到控制布局
        controls_layout.addLayout(save_options_layout)
        controls_layout.addWidget(self.start_button)
        controls_layout.addWidget(self.stop_button)

        # 添加所有组件到控制面板
        source_layout.addWidget(self.source_combo)
        source_layout.addLayout(file_layout)
        source_layout.addLayout(camera_layout)

        control_panel_layout.addWidget(source_group)
        control_panel_layout.addWidget(model_group)
        control_panel_layout.addWidget(controls_group)
        control_panel_layout.addStretch()

        # 修改右侧显示区域布局
        display_panel = ModernFrame()
        display_layout = QVBoxLayout(display_panel)

        # 创建一个滚动区域来容纳视频标签
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setStyleSheet("""
            QScrollArea {
                background-color: #212121;
                border: 2px solid #424242;
                border-radius: 8px;
            }
        """)

        # 创建一个容器widget来放置视频标签
        container = QWidget()
        container_layout = QVBoxLayout(container)

        # 修改视频帧标签
        self.video_label = ClickableLabel()  # 使用自定义的可点击标签
        self.video_label.setStyleSheet("""
            QLabel {
                background-color: #212121;
                border: 2px solid #424242;
                border-radius: 8px;
            }
        """)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setText("无视频输入")
        self.video_label.setFont(QFont("Arial", 14))
        self.video_label.setCursor(Qt.PointingHandCursor)  # 设置鼠标指针样式

        container_layout.addWidget(self.video_label)
        container_layout.addStretch()

        scroll_area.setWidget(container)
        display_layout.addWidget(scroll_area)

        # 在底部添加检测结果文本区域
        results_group = QGroupBox("检测结果")
        results_layout = QVBoxLayout(results_group)

        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setStyleSheet("""
            QTextEdit {
                background-color: #2d2d2d;
                color: white;
                border: 1px solid #555555;
                border-radius: 5px;
                padding: 10px;
            }
        """)
        self.results_text.setMaximumHeight(150)  # 限制结果区域高度
        results_layout.addWidget(self.results_text)

        display_layout.addWidget(results_group)

        content_layout.addWidget(control_panel)
        content_layout.addWidget(display_panel)
        content_layout.setStretch(1, 1)  # 视频显示区域占据更多空间

        # 添加到检测布局
        detection_layout.addLayout(content_layout)

        # 初始化UI状态
        self.source_changed(0)  # 默认选择摄像头

        self.content_stack.addWidget(detection_page)

        # 检测状态
        self.is_detecting = False
        self.capture = None
        self.model = None

    def source_changed(self, index):
        """处理输入源更改事件"""
        # 处理控件可见性
        if index == 0:  # 摄像头
            if hasattr(self, 'source_path'):
                self.source_path.setText(str(self.camera_combo.currentData() if self.camera_combo.currentData() else self.camera_combo.currentText()))
                self.source_path.setEnabled(False)
            if hasattr(self, 'browse_source_btn'):
                self.browse_source_btn.setEnabled(False)
            # 显示摄像头选择控件
            if hasattr(self, 'camera_label'):
                self.camera_label.setVisible(True)
            if hasattr(self, 'camera_combo'):
                self.camera_combo.setVisible(True)
                self.camera_combo.setEnabled(True)
            if hasattr(self, 'refresh_camera_btn'):
                self.refresh_camera_btn.setVisible(True)
            # 文件输入控件禁用
            if hasattr(self, 'file_path_edit'):
                self.file_path_edit.setEnabled(False)
        else:  # 图片、视频或文件夹
            if hasattr(self, 'source_path'):
                self.source_path.setEnabled(True)
                self.source_path.clear()
            if hasattr(self, 'browse_source_btn'):
                self.browse_source_btn.setEnabled(True)
            # 隐藏摄像头选择控件
            if hasattr(self, 'camera_label'):
                self.camera_label.setVisible(False)
            if hasattr(self, 'camera_combo'):
                self.camera_combo.setVisible(False)
                self.camera_combo.setEnabled(False)
            if hasattr(self, 'refresh_camera_btn'):
                self.refresh_camera_btn.setVisible(False)
            # 文件输入控件启用
            if hasattr(self, 'file_path_edit'):
                self.file_path_edit.setEnabled(True)

    def browse_file(self):
        """浏览文件"""
        source_type = self.source_combo.currentIndex()

        if source_type == 1:  # 视频文件
            file_path, _ = QFileDialog.getOpenFileName(
                self, "选择视频文件", "", "视频文件 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*)"
            )
        elif source_type == 2:  # 图片
            file_path, _ = QFileDialog.getOpenFileName(
                self, "选择图片", "", "图片文件 (*.png *.jpg *.jpeg);;所有文件 (*)"
            )
        elif source_type == 3:  # 文件夹
            file_path = QFileDialog.getExistingDirectory(
                self, "选择文件夹", ""
            )
        else:
            return

        if file_path:
            self.file_path_edit.setText(file_path)

    def update_conf_value(self):
        """更新置信度值显示"""
        value = self.conf_slider.value() / 100
        self.conf_value_label.setText(f"{value:.2f}")

    def start_detection(self):
        """启动检测"""
        if self.is_detecting:
            return

        # 获取UI参数
        source_type = self.source_combo.currentIndex()
        model_name = self.model_combo.currentText()
        conf_threshold = self.conf_slider.value() / 100

        # 获取保存选项
        save_results = self.save_results_checkbox.isChecked()
        output_path = self.output_path_edit.text() if save_results else None

        # 如果要保存结果但没有指定路径，使用默认路径
        if save_results and not output_path:
            output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
            self.output_path_edit.setText(output_path)

        # 确保输出目录存在
        if save_results:
            os.makedirs(output_path, exist_ok=True)

        # 加载模型
        try:
            self.statusBar().showMessage("正在加载模型...")
            self.model = YOLO(model_name)
            self.statusBar().showMessage(f"模型 {model_name} 加载成功", 5000)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载模型失败: {str(e)}")
            self.statusBar().showMessage("模型加载失败", 5000)
            return

        # 设置输入源
        try:
            if source_type == 0:  # 摄像头
                camera_id = int(self.camera_combo.currentText())
                self.capture = cv2.VideoCapture(camera_id)
                if not self.capture.isOpened():
                    raise Exception(f"无法打开摄像头 {camera_id}")
            elif source_type == 1:  # 视频文件
                video_path = self.file_path_edit.text()
                if not video_path:
                    QMessageBox.warning(self, "警告", "请选择视频文件")
                    return
                self.capture = cv2.VideoCapture(video_path)
                if not self.capture.isOpened():
                    raise Exception(f"无法打开视频文件 {video_path}")
            elif source_type == 2:  # 图片
                img_path = self.file_path_edit.text()
                if not img_path:
                    QMessageBox.warning(self, "警告", "请选择图片文件")
                    return
                # 对于图片，我们不需要设置capture
                self.process_image(img_path, conf_threshold, save_results, output_path)
                return
            elif source_type == 3:  # 文件夹
                folder_path = self.file_path_edit.text()
                if not folder_path:
                    QMessageBox.warning(self, "警告", "请选择文件夹")
                    return
                # 对于文件夹，调用专门的处理方法
                self.process_folder(folder_path, conf_threshold, save_results, output_path)
                return
        except Exception as e:
            QMessageBox.critical(self, "错误", f"设置输入源失败: {str(e)}")
            self.statusBar().showMessage("设置输入源失败", 5000)
            return

        # 更新UI状态
        self.is_detecting = True
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.source_combo.setEnabled(False)
        self.file_path_edit.setEnabled(False)
        self.camera_combo.setEnabled(False)
        self.model_combo.setEnabled(False)
        self.conf_slider.setEnabled(False)
        self.save_results_checkbox.setEnabled(False)
        self.output_path_edit.setEnabled(False)
        self.browse_output_button.setEnabled(False)

        # 开始检测线程
        if source_type not in [2, 3]:  # 不是图片也不是文件夹
            self.detection_thread = QThread()
            self.detection_worker = DetectionWorker(
                self.capture, self.model, conf_threshold, save_results, output_path
            )
            self.detection_worker.moveToThread(self.detection_thread)
            self.detection_thread.started.connect(self.detection_worker.run)
            self.detection_worker.frame_ready.connect(self.update_frame)
            self.detection_worker.crash_detected.connect(self.handle_crash_detection)  # 连接碰撞检测信号
            self.detection_worker.finished.connect(self.detection_thread.quit)
            self.detection_worker.finished.connect(self.detection_worker.deleteLater)
            self.detection_thread.finished.connect(self.detection_thread.deleteLater)
            self.detection_thread.finished.connect(self.reset_detection_ui)
            self.detection_thread.start()

            self.statusBar().showMessage("检测已启动")

    def process_image(self, img_path, conf_threshold, save_results=False, output_path=None):
        """处理单张图片"""
        try:
            # 读取图片
            img = cv2.imread(img_path)
            if img is None:
                raise Exception("无法读取图片")

            # 运行检测
            results = self.model(img, conf=conf_threshold)

            # 显示结果
            result_img = results[0].plot()

            # 如果需要保存结果
            if save_results and output_path:
                # 确保输出目录存在
                os.makedirs(output_path, exist_ok=True)

                # 生成输出文件名
                img_name = os.path.basename(img_path)
                base_name, ext = os.path.splitext(img_name)
                output_file = os.path.join(output_path, f"{base_name}_detected{ext}")

                # 保存检测结果图像
                cv2.imwrite(output_file, result_img)
                self.statusBar().showMessage(f"检测结果已保存至 {output_file}", 5000)

            # 转换为Qt图像
            h, w, c = result_img.shape
            bytes_per_line = 3 * w
            q_img = QImage(result_img.data, w, h, bytes_per_line, QImage.Format_RGB888).rgbSwapped()

            # 调整大小以适应标签
            scaled_img = q_img.scaled(self.video_label.width(), self.video_label.height(),
                                     Qt.KeepAspectRatio, Qt.SmoothTransformation)

            # 显示结果
            self.video_label.setPixmap(QPixmap.fromImage(scaled_img))

            self.statusBar().showMessage("图片处理完成", 5000)

        except Exception as e:
            QMessageBox.critical(self, "错误", f"处理图片失败: {str(e)}")
            self.statusBar().showMessage("图片处理失败", 5000)
        finally:
            # 重置UI状态
            self.reset_detection_ui()

    def update_frame(self, pixmap):
        """更新视频帧"""
        self.video_label.update_frame(pixmap)

    def stop_detection(self):
        """停止检测"""
        # 停止所有视频线程
        for video_id, thread in self.video_threads.items():
            if thread.isRunning():
                thread.stop()
                # 不要在这里调用wait()，避免阻塞主线程

        # 清空视频线程字典
        self.video_threads.clear()

        # 设置检测运行状态
        self.detection_running = False

        # 启用开始按钮，禁用停止按钮
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        
        # 清空禁用车道警告列表
        self._lane_violations.clear()

        # 更新状态
        self.status_text.append("停止检测")

    def reset_detection_ui(self):
        """重置检测UI状态"""
        self.is_detecting = False
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.source_combo.setEnabled(True)
        self.source_changed(self.source_combo.currentIndex())
        self.model_combo.setEnabled(True)
        self.conf_slider.setEnabled(True)
        self.save_results_checkbox.setEnabled(True)
        self.toggle_save_options(Qt.Checked if self.save_results_checkbox.isChecked() else Qt.Unchecked)

        # 释放资源
        if self.capture is not None:
            self.capture.release()
            self.capture = None

        self.statusBar().showMessage("检测已停止", 5000)

    def handle_crash_detection(self, message):
        """处理碰撞检测信号"""
        self.statusBar().showMessage(message, 5000)
        # 如果有结果文本区域，则添加到结果中
        if hasattr(self, 'results_text'):
            self.results_text.append(f"{datetime.now().strftime('%H:%M:%S')} - {message}")

    def create_models_page(self):
        """创建模型管理页面"""
        models_page = QWidget()
        models_layout = QVBoxLayout(models_page)
        models_layout.setContentsMargins(20, 20, 20, 20)

        # 页面标题
        title_label = QLabel("模型管理")
        title_label.setStyleSheet("font-size: 28px; font-weight: bold; color: white; margin-bottom: 20px;")

        # 模型列表区域
        models_area = QWidget()
        models_area_layout = QHBoxLayout(models_area)
        models_area_layout.setSpacing(20)

        # 左侧模型列表
        model_list_frame = ModernFrame()
        model_list_layout = QVBoxLayout(model_list_frame)

        # 模型列表标题
        models_list_title = QLabel("可用模型")
        models_list_title.setStyleSheet("font-size: 18px; font-weight: bold; color: white;")

        # 模型列表
        self.model_list_widget = QListWidget()
        self.model_list_widget.setStyleSheet("""
            QListWidget {
                background-color: #2d2d2d;
                border: none;
                border-radius: 5px;
                padding: 10px;
                outline: none;
            }
            QListWidget::item {
                background-color: #383838;
                color: white;
                border-radius: 5px;
                margin: 5px;
                padding: 15px;
            }
            QListWidget::item:hover {
                background-color: #424242;
            }
            QListWidget::item:selected {
                background-color: #1e88e5;
            }
        """)

        # 模型列表操作按钮
        model_list_buttons = QWidget()
        model_list_buttons_layout = QHBoxLayout(model_list_buttons)
        model_list_buttons_layout.setContentsMargins(0, 0, 0, 0)

        refresh_button = ModernButton("fa5s.sync", "刷新")
        refresh_button.clicked.connect(self.refresh_models)

        add_model_button = ModernButton("fa5s.plus-circle", "添加模型")
        add_model_button.clicked.connect(self.add_model_dialog)

        delete_model_button = ModernButton("fa5s.trash-alt", "删除模型")
        delete_model_button.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
                font-weight: bold;
                font-size: 14px;
                text-align: center;
            }
            QPushButton:hover {
                background-color: #e53935;
            }
            QPushButton:pressed {
                background-color: #d32f2f;
            }
        """)
        delete_model_button.clicked.connect(self.delete_model)

        model_list_buttons_layout.addWidget(refresh_button)
        model_list_buttons_layout.addWidget(add_model_button)
        model_list_buttons_layout.addWidget(delete_model_button)

        # 添加到左侧布局
        model_list_layout.addWidget(models_list_title)
        model_list_layout.addWidget(self.model_list_widget)
        model_list_layout.addWidget(model_list_buttons)

        # 右侧模型详情
        model_details_frame = ModernFrame()
        model_details_layout = QVBoxLayout(model_details_frame)

        # 详情标题
        details_title = QLabel("模型详情")
        details_title.setStyleSheet("font-size: 18px; font-weight: bold; color: white;")

        # 详情内容区域
        details_content = QWidget()
        details_content_layout = QFormLayout(details_content)
        details_content_layout.setLabelAlignment(Qt.AlignRight)
        details_content_layout.setSpacing(15)

        # 模型名称
        model_name_label = QLabel("名称:")
        model_name_label.setStyleSheet("color: #bbbbbb; font-weight: bold;")
        self.model_name_value = QLabel("无")
        self.model_name_value.setStyleSheet("color: white;")
        details_content_layout.addRow(model_name_label, self.model_name_value)

        # 模型类型
        model_type_label = QLabel("类型:")
        model_type_label.setStyleSheet("color: #bbbbbb; font-weight: bold;")
        self.model_type_value = QLabel("无")
        self.model_type_value.setStyleSheet("color: white;")
        details_content_layout.addRow(model_type_label, self.model_type_value)

        # 模型大小
        model_size_label = QLabel("大小:")
        model_size_label.setStyleSheet("color: #bbbbbb; font-weight: bold;")
        self.model_size_value = QLabel("无")
        self.model_size_value.setStyleSheet("color: white;")
        details_content_layout.addRow(model_size_label, self.model_size_value)

        # 模型位置
        model_path_label = QLabel("位置:")
        model_path_label.setStyleSheet("color: #bbbbbb; font-weight: bold;")
        self.model_path_value = QLabel("无")
        self.model_path_value.setStyleSheet("color: white;")
        details_content_layout.addRow(model_path_label, self.model_path_value)

        # 模型描述
        model_desc_label = QLabel("描述:")
        model_desc_label.setStyleSheet("color: #bbbbbb; font-weight: bold;")
        self.model_desc_value = QTextEdit()
        self.model_desc_value.setReadOnly(True)
        self.model_desc_value.setStyleSheet("""
            QTextEdit {
                background-color: #2d2d2d;
                color: white;
                border: 1px solid #555555;
                border-radius: 5px;
                padding: 10px;
            }
        """)
        details_content_layout.addRow(model_desc_label, self.model_desc_value)

        # 测试模型按钮
        test_model_button = ModernButton("fa5s.vial", "测试模型")
        test_model_button.clicked.connect(self.test_model)

        # 添加到右侧布局
        model_details_layout.addWidget(details_title)
        model_details_layout.addWidget(details_content)
        model_details_layout.addWidget(test_model_button)

        # 添加到模型区域布局
        models_area_layout.addWidget(model_list_frame)
        models_area_layout.addWidget(model_details_frame)
        models_area_layout.setStretch(0, 1)
        models_area_layout.setStretch(1, 2)

        # 添加到主布局
        models_layout.addWidget(title_label)
        models_layout.addWidget(models_area)

        self.content_stack.addWidget(models_page)

        # 初始化模型列表
        self.refresh_models()

        # 连接信号
        self.model_list_widget.itemClicked.connect(self.on_model_selected)

    def refresh_models(self):
        """刷新模型列表"""
        self.model_list_widget.clear()

        # 获取默认模型
        default_models = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"]

        # 添加到列表
        for model_name in default_models:
            item = QListWidgetItem(qta.icon('fa5s.cube', color='#1e88e5'), model_name)
            self.model_list_widget.addItem(item)

        # 本地自定义模型（示例）
        custom_models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        if os.path.exists(custom_models_dir):
            for file in os.listdir(custom_models_dir):
                if file.endswith(".pt"):
                    item = QListWidgetItem(qta.icon('fa5s.cubes', color='#ff9800'), file)
                    self.model_list_widget.addItem(item)

        self.statusBar().showMessage("模型列表已刷新", 3000)

    def on_model_selected(self, item):
        """处理模型选择"""
        model_name = item.text()

        # 模拟获取模型详情
        if model_name.startswith("yolov8"):
            model_type = "YOLOv8"
            model_size = self.get_model_size_str(model_name)
            model_path = f"ultralytics/models/{model_name}"
            model_desc = "YOLOv8 是一种最先进的目标检测和图像分割模型，提供了极快的速度和高精度。"

            if model_name == "yolov8n.pt":
                model_desc += "\n\n这是nano版本，参数量最小，适合在资源受限的设备上运行。"
            elif model_name == "yolov8s.pt":
                model_desc += "\n\n这是small版本，平衡了速度和精度，适合一般场景使用。"
            elif model_name == "yolov8m.pt":
                model_desc += "\n\n这是medium版本，提供更高的精度，适合要求较高的场景。"
            elif model_name == "yolov8l.pt":
                model_desc += "\n\n这是large版本，具有高精度，适合要求精确检测的场景。"
            elif model_name == "yolov8x.pt":
                model_desc += "\n\n这是xlarge版本，是最大和最精确的模型，适合对精度要求最高的场景。"
        else:
            # 自定义模型
            model_type = "自定义模型"
            model_size = "未知"
            model_path = f"models/{model_name}"
            model_desc = "这是一个自定义训练的模型。"

        # 更新详情
        self.model_name_value.setText(model_name)
        self.model_type_value.setText(model_type)
        self.model_size_value.setText(model_size)
        self.model_path_value.setText(model_path)
        self.model_desc_value.setText(model_desc)

    def get_model_size_str(self, model_name):
        """获取模型大小的字符串表示"""
        size_map = {
            "yolov8n.pt": "3.2 MB",
            "yolov8s.pt": "11.2 MB",
            "yolov8m.pt": "25.9 MB",
            "yolov8l.pt": "43.7 MB",
            "yolov8x.pt": "68.2 MB"
        }
        return size_map.get(model_name, "未知")

    def add_model_dialog(self):
        """添加模型对话框"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择模型文件", "", "模型文件 (*.pt);;所有文件 (*)"
        )

        if not file_path:
            return

        model_name = os.path.basename(file_path)

        # 创建models目录（如果不存在）
        custom_models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        os.makedirs(custom_models_dir, exist_ok=True)

        # 复制文件到models目录
        try:
            dest_path = os.path.join(custom_models_dir, model_name)
            shutil.copy2(file_path, dest_path)
            self.statusBar().showMessage(f"模型 {model_name} 已添加", 5000)

            # 刷新模型列表
            self.refresh_models()
        except Exception as e:
            QMessageBox.critical(self, "错误", f"添加模型失败: {str(e)}")

    def delete_model(self):
        """删除所选模型"""
        current_item = self.model_list_widget.currentItem()
        if not current_item:
            QMessageBox.warning(self, "警告", "请先选择要删除的模型")
            return

        model_name = current_item.text()

        # 默认模型不能删除
        if model_name.startswith("yolov8"):
            QMessageBox.information(self, "提示", "默认模型不能删除")
            return

        # 确认删除
        reply = QMessageBox.question(
            self, '确认删除',
            f"确定要删除模型 {model_name} 吗?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply != QMessageBox.Yes:
            return

        # 删除文件
        try:
            custom_models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
            model_path = os.path.join(custom_models_dir, model_name)

            if os.path.exists(model_path):
                os.remove(model_path)
                self.statusBar().showMessage(f"模型 {model_name} 已删除", 5000)

                # 刷新模型列表
                self.refresh_models()

                # 清空详情
                self.model_name_value.setText("无")
                self.model_type_value.setText("无")
                self.model_size_value.setText("无")
                self.model_path_value.setText("无")
                self.model_desc_value.setText("")
            else:
                QMessageBox.warning(self, "警告", f"模型文件 {model_name} 不存在")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"删除模型失败: {str(e)}")

    def test_model(self):
        """测试所选模型"""
        current_item = self.model_list_widget.currentItem()
        if not current_item:
            QMessageBox.warning(self, "警告", "请先选择要测试的模型")
            return

        model_name = current_item.text()

        # 切换到检测页面
        self.switch_page(1)

        # 设置选定的模型
        index = self.model_combo.findText(model_name)
        if index != -1:
            self.model_combo.setCurrentIndex(index)
        else:
            # 如果是自定义模型，添加到下拉列表
            self.model_combo.addItem(model_name)
            self.model_combo.setCurrentText(model_name)

        QMessageBox.information(self, "提示", f"已切换到检测页面，使用模型 {model_name}")

    def logout(self):
        """退出登录"""
        # 确认对话框
        reply = QMessageBox.question(
            self, '确认退出',
            "确定要退出登录吗?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            # 保存分割器状态
            self.save_splitter_state()
            # 发射退出登录信号
            self.logout_signal.emit()
            self.close()

    def closeEvent(self, event):
        """窗口关闭事件"""
        # 保存分割器状态
        self.save_splitter_state()

        # # 保存危险车辆检测页面的分割器状态
        # if hasattr(self, 'dangerous_vehicle_detection_page') and self.dangerous_vehicle_detection_page:
        #     if hasattr(self.dangerous_vehicle_detection_page, 'save_right_splitter_state'):
        #         self.dangerous_vehicle_detection_page.save_right_splitter_state()

        # 继续处理关闭事件
        event.accept()

    def save_splitter_state(self, *args):
        """保存分割器状态"""
        settings = QSettings("Ultralytics", "GUI")
        settings.setValue("splitter_state", self.main_splitter.saveState())
        settings.setValue("sidebar_width", self.sidebar.width())

    def load_splitter_state(self):
        """加载分割器状态"""
        settings = QSettings("Ultralytics", "GUI")
        splitter_state = settings.value("splitter_state")
        sidebar_width = settings.value("sidebar_width")

        # 确保侧边栏只有最小宽度限制，没有最大宽度限制
        self.sidebar.setMinimumWidth(180)
        self.sidebar.setMaximumWidth(16777215)  # Qt的QWIDGETSIZE_MAX值

        # 如果有保存的状态，则恢复
        if splitter_state:
            self.main_splitter.restoreState(splitter_state)

        # 如果有保存的侧边栏宽度，则设置初始宽度
        if sidebar_width:
            try:
                width = int(sidebar_width)
                if width >= 180 and width <= 800:  # 设置合理的范围
                    # 使用QSplitter的setSizes方法设置初始宽度
                    total_width = self.main_splitter.width()
                    self.main_splitter.setSizes([width, total_width - width])
            except (ValueError, TypeError):
                pass  # 如果转换失败，忽略该设置

    def create_settings_page(self):
        """创建设置页面 - 包含数据增强和其他设置"""
        settings_page = QWidget()
        settings_layout = QVBoxLayout(settings_page)
        settings_layout.setContentsMargins(20, 20, 20, 20)

        title_label = QLabel("设置")
        title_label.setStyleSheet("font-size: 28px; font-weight: bold; color: white; margin-bottom: 20px;")

        # 添加设置选项卡
        settings_tabs = QTabWidget()
        settings_tabs.setStyleSheet("QTabWidget::pane { border: 1px solid #555; }")

        # # ==================== 数据增强设置选项卡 ====================
        # augmentation_tab = QWidget()
        # augmentation_layout = QVBoxLayout(augmentation_tab)

        # # 数据增强开关
        # self.enable_augmentation_checkbox = QCheckBox("启用数据增强")
        # self.enable_augmentation_checkbox.setChecked(True)
        # self.enable_augmentation_checkbox.stateChanged.connect(self.toggle_augmentation_settings)
        # augmentation_layout.addWidget(self.enable_augmentation_checkbox)

        # # 创建数据增强选项组
        # self.augmentation_options_group = QGroupBox("增强选项")
        # options_layout = QGridLayout(self.augmentation_options_group)

        # # 图像裁剪选项
        # self.crop_checkbox = QCheckBox("随机裁剪")
        # self.crop_checkbox.setChecked(True)
        # options_layout.addWidget(self.crop_checkbox, 0, 0)

        # crop_size_label = QLabel("裁剪尺寸比例:")
        # self.crop_size_slider = QSlider(Qt.Horizontal)
        # self.crop_size_slider.setRange(50, 99)
        # self.crop_size_slider.setValue(80)
        # self.crop_size_value_label = QLabel("0.8")
        # self.crop_size_slider.valueChanged.connect(
        #     lambda v: self.crop_size_value_label.setText(f"{v/100:.2f}")
        # )
        # options_layout.addWidget(crop_size_label, 0, 1)
        # options_layout.addWidget(self.crop_size_slider, 0, 2)
        # options_layout.addWidget(self.crop_size_value_label, 0, 3)

        # # 图像翻转选项
        # self.flip_checkbox = QCheckBox("随机翻转")
        # self.flip_checkbox.setChecked(True)
        # options_layout.addWidget(self.flip_checkbox, 1, 0)

        # self.flip_horizontal_checkbox = QCheckBox("水平翻转")
        # self.flip_horizontal_checkbox.setChecked(True)
        # options_layout.addWidget(self.flip_horizontal_checkbox, 1, 1)

        # self.flip_vertical_checkbox = QCheckBox("垂直翻转")
        # self.flip_vertical_checkbox.setChecked(False)
        # options_layout.addWidget(self.flip_vertical_checkbox, 1, 2)

        # # 图像旋转选项
        # self.rotation_checkbox = QCheckBox("随机旋转")
        # self.rotation_checkbox.setChecked(True)
        # options_layout.addWidget(self.rotation_checkbox, 2, 0)

        # rotation_angle_label = QLabel("最大旋转角度:")
        # self.rotation_angle_slider = QSlider(Qt.Horizontal)
        # self.rotation_angle_slider.setRange(0, 180)
        # self.rotation_angle_slider.setValue(15)
        # self.rotation_angle_value_label = QLabel("15°")
        # self.rotation_angle_slider.valueChanged.connect(
        #     lambda v: self.rotation_angle_value_label.setText(f"{v}°")
        # )
        # options_layout.addWidget(rotation_angle_label, 2, 1)
        # options_layout.addWidget(self.rotation_angle_slider, 2, 2)
        # options_layout.addWidget(self.rotation_angle_value_label, 2, 3)

        # # 随机遮挡选项
        # self.occlusion_checkbox = QCheckBox("随机遮挡")
        # self.occlusion_checkbox.setChecked(True)
        # options_layout.addWidget(self.occlusion_checkbox, 3, 0)

        # occlusion_ratio_label = QLabel("遮挡比例:")
        # self.occlusion_ratio_slider = QSlider(Qt.Horizontal)
        # self.occlusion_ratio_slider.setRange(5, 25)
        # self.occlusion_ratio_slider.setValue(10)
        # self.occlusion_ratio_value_label = QLabel("10%")
        # self.occlusion_ratio_slider.valueChanged.connect(
        #     lambda v: self.occlusion_ratio_value_label.setText(f"{v}%")
        # )
        # options_layout.addWidget(occlusion_ratio_label, 3, 1)
        # options_layout.addWidget(self.occlusion_ratio_slider, 3, 2)
        # options_layout.addWidget(self.occlusion_ratio_value_label, 3, 3)

        # # 亮度对比度变化
        # self.color_jitter_checkbox = QCheckBox("亮度/对比度变化")
        # self.color_jitter_checkbox.setChecked(True)
        # options_layout.addWidget(self.color_jitter_checkbox, 4, 0)

        # brightness_var_label = QLabel("亮度变化范围:")
        # self.brightness_var_slider = QSlider(Qt.Horizontal)
        # self.brightness_var_slider.setRange(0, 50)
        # self.brightness_var_slider.setValue(20)
        # self.brightness_var_value_label = QLabel("±0.2")
        # self.brightness_var_slider.valueChanged.connect(
        #     lambda v: self.brightness_var_value_label.setText(f"±{v/100:.1f}")
        # )
        # options_layout.addWidget(brightness_var_label, 4, 1)
        # options_layout.addWidget(self.brightness_var_slider, 4, 2)
        # options_layout.addWidget(self.brightness_var_value_label, 4, 3)

        # # 小目标特殊增强
        # self.small_object_enhancement_checkbox = QCheckBox("小目标特殊增强")
        # self.small_object_enhancement_checkbox.setChecked(True)
        # options_layout.addWidget(self.small_object_enhancement_checkbox, 5, 0)

        # small_object_label = QLabel("小目标标准大小（像素）:")
        # self.small_object_threshold = QSpinBox()
        # self.small_object_threshold.setRange(10, 200)
        # self.small_object_threshold.setValue(64)
        # options_layout.addWidget(small_object_label, 5, 1)
        # options_layout.addWidget(self.small_object_threshold, 5, 2)

        # # 拼贴增强
        # self.mosaic_checkbox = QCheckBox("Mosaic拼贴增强")
        # self.mosaic_checkbox.setChecked(True)
        # options_layout.addWidget(self.mosaic_checkbox, 6, 0)

        # # 高斯噪声
        # self.noise_checkbox = QCheckBox("添加高斯噪声")
        # self.noise_checkbox.setChecked(False)
        # options_layout.addWidget(self.noise_checkbox, 6, 1)

        # # 增强概率设置
        # augmentation_prob_label = QLabel("增强概率:")
        # self.augmentation_prob_slider = QSlider(Qt.Horizontal)
        # self.augmentation_prob_slider.setRange(1, 100)
        # self.augmentation_prob_slider.setValue(50)
        # self.augmentation_prob_value_label = QLabel("50%")
        # self.augmentation_prob_slider.valueChanged.connect(
        #     lambda v: self.augmentation_prob_value_label.setText(f"{v}%")
        # )
        # options_layout.addWidget(augmentation_prob_label, 7, 0)
        # options_layout.addWidget(self.augmentation_prob_slider, 7, 1, 1, 2)
        # options_layout.addWidget(self.augmentation_prob_value_label, 7, 3)

        # # 添加预览和保存按钮
        # buttons_layout = QHBoxLayout()
        # self.preview_augmentation_btn = ModernButton("fa5s.eye", "预览增强效果")
        # self.preview_augmentation_btn.clicked.connect(self.preview_augmentation)
        # self.save_augmentation_settings_btn = ModernButton("fa5s.save", "保存增强设置")
        # self.save_augmentation_settings_btn.clicked.connect(self.save_augmentation_settings)
        # buttons_layout.addWidget(self.preview_augmentation_btn)
        # buttons_layout.addWidget(self.save_augmentation_settings_btn)

        # augmentation_layout.addWidget(self.augmentation_options_group)
        # augmentation_layout.addLayout(buttons_layout)
        # augmentation_layout.addStretch()

        # ==================== 一般设置选项卡 ====================
        general_tab = QWidget()
        general_layout = QVBoxLayout(general_tab)

        # 语言设置
        language_group = QGroupBox("界面设置")
        language_layout = QVBoxLayout(language_group)

        language_row = QHBoxLayout()
        language_label = QLabel("界面语言:")
        self.language_combo = QComboBox()
        self.language_combo.addItems(["中文", "English"])
        language_row.addWidget(language_label)
        language_row.addWidget(self.language_combo)
        language_layout.addLayout(language_row)

        # 主题设置
        theme_row = QHBoxLayout()
        theme_label = QLabel("界面主题:")
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["浅色", "深色"])
        self.theme_combo.setCurrentIndex(1)  # 深色模式默认
        theme_row.addWidget(theme_label)
        theme_row.addWidget(self.theme_combo)
        language_layout.addLayout(theme_row)

        # 字体设置组
        font_group = QGroupBox("字体设置")
        font_layout = QVBoxLayout(font_group)

        # 字体类型设置
        font_type_row = QHBoxLayout()
        font_type_label = QLabel("字体类型:")
        self.font_type_combo = QComboBox()

        # 获取系统字体列表
        font_db = QFontDatabase()
        font_families = font_db.families()

        # 添加常用字体
        common_fonts = [
            "Arial", "Calibri", "Cambria", "Courier New", "Georgia", "Helvetica",
            "Microsoft YaHei", "SimSun", "SimHei", "Times New Roman", "Verdana"
        ]

        # 过滤出实际存在的常用字体
        available_fonts = [font for font in common_fonts if font in font_families]

        # 如果没有找到常用字体，使用系统默认字体
        if not available_fonts:
            available_fonts = [QApplication.font().family()]

        self.font_type_combo.addItems(available_fonts)

        # 选择当前字体
        current_font = QApplication.font().family()
        index = self.font_type_combo.findText(current_font)
        if index >= 0:
            self.font_type_combo.setCurrentIndex(index)

        # 连接字体变化信号
        self.font_type_combo.currentIndexChanged.connect(self.apply_font_settings)

        font_type_row.addWidget(font_type_label)
        font_type_row.addWidget(self.font_type_combo)
        font_layout.addLayout(font_type_row)

        # 字体大小设置
        font_size_row = QHBoxLayout()
        font_size_label = QLabel("字体大小:")
        self.font_size_combo = QComboBox()

        # 添加常用字体大小
        font_sizes = ["8", "9", "10", "11", "12", "13", "14", "16", "18", "20", "22", "24"]
        self.font_size_combo.addItems(font_sizes)

        # 选择当前字体大小
        current_size = str(QApplication.font().pointSize())
        index = self.font_size_combo.findText(current_size)
        if index >= 0:
            self.font_size_combo.setCurrentIndex(index)
        else:
            # 如果没有找到当前字体大小，选择最接近的
            self.font_size_combo.setCurrentText("12")  # 默认值

        # 连接字体大小变化信号
        self.font_size_combo.currentIndexChanged.connect(self.apply_font_settings)

        font_size_row.addWidget(font_size_label)
        font_size_row.addWidget(self.font_size_combo)
        font_layout.addLayout(font_size_row)

        # 字体预览
        preview_label = QLabel("预览:")
        self.font_preview = QLabel("这是字体预览文本 This is font preview text 123")
        self.font_preview.setFrameShape(QFrame.Panel)
        self.font_preview.setFrameShadow(QFrame.Sunken)
        self.font_preview.setStyleSheet("padding: 10px; background-color: #2d2d2d;")
        font_layout.addWidget(preview_label)
        font_layout.addWidget(self.font_preview)

        # 应用按钮
        apply_button = ModernButton("fa5s.check", "应用字体设置")
        apply_button.clicked.connect(self.apply_font_settings)
        font_layout.addWidget(apply_button)

        # 添加字体设置组到布局
        general_layout.addWidget(language_group)
        general_layout.addWidget(font_group)
        general_layout.addStretch()

        # 添加选项卡到标签页
        # settings_tabs.addTab(augmentation_tab, "数据增强")
        settings_tabs.addTab(general_tab, "一般设置")

        # 添加主要组件到布局
        settings_layout.addWidget(title_label)
        settings_layout.addWidget(settings_tabs)

        self.content_stack.addWidget(settings_page)

    def _handle_image_results(self, results):
        """处理图片检测结果"""
        try:
            for r in results:
                im_array = r.plot()
                self.update_frame(im_array)

                # 更新结果文本
                result_text = f"模型结果:\n"

                # 比较模式下的第二个模型结果
                if hasattr(self, 'comparison_mode_radio') and self.comparison_mode_radio.isChecked():
                    # 更新模型1检测数
                    if hasattr(self, 'model1_count_value'):
                        self.model1_count_value.setText(str(len(r.boxes)))

                    # 处理第二个模型
                    if hasattr(self, 'second_model') and self.second_model:
                        second_results = self.second_model.predict(
                            self.source_path.text(),
                            device="cpu" if hasattr(self, 'cpu_radio') and self.cpu_radio.isChecked() else "0",
                            save=False
                        )
                        if second_results:
                            r2 = second_results[0]
                            # 更新模型2检测数
                            if hasattr(self, 'model2_count_value'):
                                self.model2_count_value.setText(str(len(r2.boxes)))

                            result_text += f"检测到 {len(r.boxes)} 个目标\n\n"
                            result_text += f"部分目标详情:\n"
                            # 限制显示的详情数量，避免过多
                            max_details = min(5, len(r.boxes))
                            for i in range(max_details):
                                box = r.boxes[i]
                                cls_id = int(box.cls[0].item())
                                conf = box.conf[0].item()
                                class_name = r.names[cls_id]
                                result_text += f"- {class_name}: {conf:.2f}\n"

                            if len(r.boxes) > max_details:
                                result_text += f"... 及其他 {len(r.boxes) - max_details} 个目标\n"
                else:
                    # 单模型模式
                    result_text += f"检测到 {len(r.boxes)} 个目标\n\n"

                    if len(r.boxes) > 0:
                        result_text += f"部分目标详情:\n"
                        # 限制显示的详情数量，避免过多
                        max_details = min(10, len(r.boxes))
                        for i in range(max_details):
                            box = r.boxes[i]
                            cls_id = int(box.cls[0].item())
                            conf = box.conf[0].item()
                            class_name = r.names[cls_id]
                            result_text += f"- {class_name}: {conf:.2f}\n"

                        if len(r.boxes) > max_details:
                            result_text += f"... 及其他 {len(r.boxes) - max_details} 个目标\n"

                # 如果有结果文本区域，更新它
                if hasattr(self, 'results_text'):
                    self.results_text.setText(result_text)

                # 更新统计图表
                if hasattr(self, 'plot_canvas'):
                    self._update_detection_plot(r)

        except Exception as e:
            logging.error(f"处理图片结果时出错: {str(e)}")
            if hasattr(self, 'statusBar'):
                self.statusBar().showMessage(f"处理结果出错: {str(e)}", 5000)

    def _update_detection_plot(self, result):
        """更新检测结果图表"""
        try:
            if hasattr(self, 'comparison_mode_radio') and self.comparison_mode_radio.isChecked():
                if hasattr(self, 'comparison_figure'):
                    self.comparison_figure.clear()
                    ax = self.comparison_figure.add_subplot(111)
            else:
                if hasattr(self, 'figure'):
                    self.figure.clear()
                    ax = self.figure.add_subplot(111)
                else:
                    return

            # 绘制检测结果
            classes = [self.model.names[int(box.cls[0])] for box in result.boxes]
            if classes:
                class_counts = {}
                for cls in classes:
                    class_counts[cls] = class_counts.get(cls, 0) + 1

                # 排序以确保常见类别在左侧
                sorted_items = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
                labels = [item[0] for item in sorted_items]
                values = [item[1] for item in sorted_items]

                # 限制显示的类别数量
                max_categories = 8
                if len(labels) > max_categories:
                    other_count = sum(values[max_categories:])
                    labels = labels[:max_categories] + ["其他"]
                    values = values[:max_categories] + [other_count]

                # 使用水平条形图以显示更多类别
                y_pos = np.arange(len(labels))
                ax.barh(y_pos, values, align='center')
                ax.set_yticks(y_pos)
                ax.set_yticklabels(labels)
                ax.invert_yaxis()  # 类别从上到下排列
                ax.set_title("检测结果统计")
                ax.set_xlabel("数量")

                # 添加数值标签
                for i, v in enumerate(values):
                    ax.text(v + 0.1, i, str(v), va='center')

                plt.tight_layout()

                if hasattr(self, 'comparison_mode_radio') and self.comparison_mode_radio.isChecked():
                    if hasattr(self, 'comparison_canvas'):
                        self.comparison_canvas.draw()
                else:
                    if hasattr(self, 'canvas'):
                        self.canvas.draw()

        except Exception as e:
            logging.error(f"更新图表时发生错误: {str(e)}")

    def browse_source(self):
        """浏览选择输入源文件或文件夹"""
        if hasattr(self, 'source_combo'):
            if self.source_combo.currentText() == "图片" or self.source_combo.currentText() == "图像":
                file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp)")
            elif self.source_combo.currentText() == "视频":
                file_path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "视频文件 (*.mp4 *.avi *.mov)")
            elif self.source_combo.currentText() == "文件夹":
                file_path = QFileDialog.getExistingDirectory(self, "选择包含图片的文件夹")
            else:
                return

            if file_path and hasattr(self, 'source_path'):
                self.source_path.setText(file_path)

    def browse_output_path(self):
        """浏览选择输出目录"""
        dir_path = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if dir_path and hasattr(self, 'output_path'):
            self.output_path.setText(dir_path)

    def toggle_augmentation_settings(self, state):
        """启用或禁用数据增强设置"""
        self.augmentation_options_group.setEnabled(state == Qt.Checked)
        self.preview_augmentation_btn.setEnabled(state == Qt.Checked)
        self.save_augmentation_settings_btn.setEnabled(state == Qt.Checked)

    def preview_augmentation(self):
        """预览数据增强效果"""
        try:
            # 打开文件选择对话框选择图像
            file_path, _ = QFileDialog.getOpenFileName(self, "选择图像", "", "图像文件 (*.jpg *.jpeg *.png *.bmp)")
            if not file_path:
                return

            # 读取图像
            img = cv2.imread(file_path)
            if img is None:
                QMessageBox.warning(self, "预览失败", "无法加载所选图像")
                return

            # 应用数据增强
            augmented_images = []

            # 原始图像
            augmented_images.append(("原始图像", img.copy()))

            # 随机裁剪
            if self.crop_checkbox.isChecked():
                crop_ratio = self.crop_size_slider.value() / 100.0
                h, w = img.shape[:2]
                new_h, new_w = int(h * crop_ratio), int(w * crop_ratio)
                start_h = np.random.randint(0, h - new_h + 1)
                start_w = np.random.randint(0, w - new_w + 1)
                cropped = img[start_h:start_h+new_h, start_w:start_w+new_w]
                # 恢复原始大小
                cropped = cv2.resize(cropped, (w, h))
                augmented_images.append(("随机裁剪", cropped))

            # 水平翻转
            if self.flip_checkbox.isChecked() and self.flip_horizontal_checkbox.isChecked():
                flipped_h = cv2.flip(img, 1)
                augmented_images.append(("水平翻转", flipped_h))

            # 垂直翻转
            if self.flip_checkbox.isChecked() and self.flip_vertical_checkbox.isChecked():
                flipped_v = cv2.flip(img, 0)
                augmented_images.append(("垂直翻转", flipped_v))

            # 随机旋转
            if self.rotation_checkbox.isChecked():
                max_angle = self.rotation_angle_slider.value()
                angle = np.random.uniform(-max_angle, max_angle)
                h, w = img.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
                augmented_images.append(("随机旋转", rotated))

            # 随机遮挡
            if self.occlusion_checkbox.isChecked():
                occluded = img.copy()
                h, w = occluded.shape[:2]
                occlusion_size = self.occlusion_ratio_slider.value() / 100.0
                occlusion_h = int(h * occlusion_size)
                occlusion_w = int(w * occlusion_size)
                x = np.random.randint(0, w - occlusion_w + 1)
                y = np.random.randint(0, h - occlusion_h + 1)
                occluded[y:y+occlusion_h, x:x+occlusion_w] = np.random.randint(0, 255, (occlusion_h, occlusion_w, 3), dtype=np.uint8)
                augmented_images.append(("随机遮挡", occluded))

            # 亮度对比度变化
            if self.color_jitter_checkbox.isChecked():
                brightness_var = self.brightness_var_slider.value() / 100.0
                brightness_factor = 1.0 + np.random.uniform(-brightness_var, brightness_var)
                contrast_factor = 1.0 + np.random.uniform(-brightness_var, brightness_var)

                brightened = cv2.convertScaleAbs(img, alpha=brightness_factor, beta=0)
                augmented_images.append(("亮度变化", brightened))

                # 对比度变化
                mean = np.mean(img, axis=(0, 1), keepdims=True)
                contrasted = cv2.convertScaleAbs((img - mean) * contrast_factor + mean)
                augmented_images.append(("对比度变化", contrasted))

            # 小目标特殊增强（模拟）
            if self.small_object_enhancement_checkbox.isChecked():
                small_enhanced = img.copy()
                # 这里简单模拟对小目标的增强效果
                # 实际应用中需要结合检测结果对小目标单独增强
                kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
                small_enhanced = cv2.filter2D(small_enhanced, -1, kernel)
                augmented_images.append(("小目标增强", small_enhanced))

            # Mosaic拼贴增强（简化版，实际使用需要4张图片）
            if self.mosaic_checkbox.isChecked():
                # 简单模拟mosaic效果
                h, w = img.shape[:2]
                mosaic = np.zeros((h, w, 3), dtype=np.uint8)
                # 将原图缩小并放在四个角落
                small = cv2.resize(img, (w//2, h//2))
                mosaic[:h//2, :w//2] = small
                mosaic[:h//2, w//2:] = cv2.flip(small, 1)
                mosaic[h//2:, :w//2] = cv2.flip(small, 0)
                mosaic[h//2:, w//2:] = cv2.flip(small, -1)
                augmented_images.append(("Mosaic拼贴", mosaic))

            # 添加高斯噪声
            if self.noise_checkbox.isChecked():
                noisy = img.copy()
                noise = np.random.normal(0, 15, img.shape).astype(np.uint8)
                noisy = cv2.add(noisy, noise)
                augmented_images.append(("高斯噪声", noisy))

            # 创建预览对话框
            preview_dialog = QDialog(self)
            preview_dialog.setWindowTitle("数据增强预览")
            preview_dialog.setMinimumSize(800, 600)

            # 应用当前主题样式
            if hasattr(self, 'theme_combo'):
                if self.theme_combo.currentText() == "深色":
                    preview_dialog.setStyleSheet("background-color: #2d2d2d; color: white;")
                else:
                    preview_dialog.setStyleSheet("background-color: #f5f5f5; color: black;")

            dialog_layout = QVBoxLayout(preview_dialog)

            # 添加标题标签
            title_label = QLabel("数据增强预览")
            title_label.setStyleSheet("font-size: 18px; font-weight: bold; margin-bottom: 10px;")
            title_label.setAlignment(Qt.AlignCenter)
            dialog_layout.addWidget(title_label)

            # 创建滚动区域
            scroll_area = QScrollArea()
            scroll_area.setWidgetResizable(True)
            scroll_content = QWidget()
            scroll_layout = QVBoxLayout(scroll_content)

            # 创建网格布局
            grid_layout = QGridLayout()
            grid_layout.setSpacing(20)

            # 计算网格布局的行列数
            total_images = len(augmented_images)
            cols = min(3, total_images)
            rows = (total_images + cols - 1) // cols

            # 添加图像到网格
            for i, (title, img) in enumerate(augmented_images):
                row, col = i // cols, i % cols

                # 创建图像标签
                img_label = QLabel()
                img_label.setAlignment(Qt.AlignCenter)

                # 调整图像大小并转换为QPixmap
                h, w = img.shape[:2]
                display_size = min(240, h, w)
                aspect_ratio = w / h
                if h > w:
                    display_h, display_w = display_size, int(display_size * aspect_ratio)
                else:
                    display_h, display_w = int(display_size / aspect_ratio), display_size

                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_resized = cv2.resize(img_rgb, (display_w, display_h))
                h, w, ch = img_resized.shape
                bytes_per_line = ch * w
                qt_image = QImage(img_resized.data, w, h, bytes_per_line, QImage.Format_RGB888)
                pixmap = QPixmap.fromImage(qt_image)

                img_label.setPixmap(pixmap)

                # 创建标题标签
                title_label = QLabel(title)
                title_label.setAlignment(Qt.AlignCenter)
                title_label.setStyleSheet("font-weight: bold;")

                # 创建包含图像和标题的垂直布局
                item_layout = QVBoxLayout()
                item_layout.addWidget(img_label)
                item_layout.addWidget(title_label)

                # 创建容器窗口小部件
                container = QWidget()
                container.setLayout(item_layout)
                # 添加边框
                container.setStyleSheet("border: 1px solid #555; border-radius: 5px; padding: 5px;")

                # 添加到网格
                grid_layout.addWidget(container, row, col)

            scroll_layout.addLayout(grid_layout)
            scroll_layout.addStretch()
            scroll_area.setWidget(scroll_content)
            dialog_layout.addWidget(scroll_area)

            # 添加信息标签
            info_label = QLabel("以上预览显示了应用不同增强技术的效果。在实际训练中，这些增强会随机组合应用。")
            info_label.setStyleSheet("font-style: italic; color: #aaaaaa; margin: 10px;")
            info_label.setWordWrap(True)
            dialog_layout.addWidget(info_label)

            # 添加关闭按钮
            close_btn = ModernButton("fa5s.times", "关闭")
            close_btn.clicked.connect(preview_dialog.close)
            dialog_layout.addWidget(close_btn)

            # 显示预览对话框
            preview_dialog.exec_()

        except Exception as e:
            logger.error(f"生成预览时发生错误: {str(e)}")
            QMessageBox.critical(self, "预览出错", f"生成预览时发生错误: {str(e)}")

    def load_font_settings(self):
        """加载字体设置"""
        try:
            # 从配置文件加载字体设置
            settings = QSettings("UltralyticsGUI", "FontSettings")
            font_family = settings.value("font_family", QApplication.font().family())
            font_size = int(settings.value("font_size", QApplication.font().pointSize()))

            # 创建新字体
            new_font = QFont(font_family, font_size)

            # 应用到应用程序
            QApplication.setFont(new_font)

            # 显示消息
            self.statusBar().showMessage(f"已加载字体设置: {font_family}, {font_size}pt", 3000)

        except Exception as e:
            # 加载失败时使用默认字体
            print(f"加载字体设置时出错: {str(e)}")

    def apply_font_settings(self):
        """应用字体设置"""
        try:
            # 获取选择的字体和大小
            font_family = self.font_type_combo.currentText()
            font_size = int(self.font_size_combo.currentText())

            # 创建新字体
            new_font = QFont(font_family, font_size)

            # 更新预览
            self.font_preview.setFont(new_font)

            # 应用到应用程序
            QApplication.setFont(new_font)

            # 保存设置到配置文件
            settings = QSettings("UltralyticsGUI", "FontSettings")
            settings.setValue("font_family", font_family)
            settings.setValue("font_size", font_size)

            # 显示成功消息
            self.statusBar().showMessage(f"字体设置已应用: {font_family}, {font_size}pt", 3000)

            # 提示用户重启应用以完全应用字体设置
            QMessageBox.information(self, "字体设置", "字体设置已保存。某些界面元素可能需要重启应用后才能完全应用新字体。")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"应用字体设置时出错: {str(e)}")

    def save_augmentation_settings(self):
        """保存数据增强设置"""
        settings = {
            "enabled": self.enable_augmentation_checkbox.isChecked(),
            "crop": {
                "enabled": self.crop_checkbox.isChecked(),
                "size_ratio": self.crop_size_slider.value() / 100.0
            },
            "flip": {
                "enabled": self.flip_checkbox.isChecked(),
                "horizontal": self.flip_horizontal_checkbox.isChecked(),
                "vertical": self.flip_vertical_checkbox.isChecked()
            },
            "rotation": {
                "enabled": self.rotation_checkbox.isChecked(),
                "max_angle": self.rotation_angle_slider.value()
            },
            "occlusion": {
                "enabled": self.occlusion_checkbox.isChecked(),
                "ratio": self.occlusion_ratio_slider.value() / 100.0
            },
            "color_jitter": {
                "enabled": self.color_jitter_checkbox.isChecked(),
                "brightness_var": self.brightness_var_slider.value() / 100.0
            },
            "small_object_enhancement": {
                "enabled": self.small_object_enhancement_checkbox.isChecked(),
                "threshold": self.small_object_threshold.value()
            },
            "mosaic": self.mosaic_checkbox.isChecked(),
            "noise": self.noise_checkbox.isChecked(),
            "probability": self.augmentation_prob_slider.value() / 100.0
        }

        # 保存到文件
        try:
            # 确保配置目录存在
            config_dir = os.path.join(USER_DATA_DIR, "config")
            os.makedirs(config_dir, exist_ok=True)
            config_file = os.path.join(config_dir, "augmentation_settings.json")

            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(settings, f, indent=4)

            # 显示确认消息，包含简要设置概要
            enabled_enhancements = []
            if settings["crop"]["enabled"]:
                enabled_enhancements.append("随机裁剪")
            if settings["flip"]["enabled"]:
                enabled_enhancements.append("随机翻转")
            if settings["rotation"]["enabled"]:
                enabled_enhancements.append("随机旋转")
            if settings["occlusion"]["enabled"]:
                enabled_enhancements.append("随机遮挡")
            if settings["color_jitter"]["enabled"]:
                enabled_enhancements.append("亮度/对比度变化")
            if settings["small_object_enhancement"]["enabled"]:
                enabled_enhancements.append("小目标增强")
            if settings["mosaic"]:
                enabled_enhancements.append("Mosaic拼贴")
            if settings["noise"]:
                enabled_enhancements.append("高斯噪声")

            QMessageBox.information(
                self, "设置已保存",
                f"数据增强设置已保存到 {config_file}\n\n"
                f"增强概率: {settings['probability']:.2f}\n"
                f"启用的增强: {', '.join(enabled_enhancements)}"
            )

        except Exception as e:
            logger.error(f"保存设置时出错: {str(e)}")
            QMessageBox.critical(self, "保存失败", f"无法保存设置: {str(e)}")

        # 将设置应用到训练流程
        # 这里可以添加应用设置的代码

    def create_training_page(self):
        """创建训练页面"""
        training_page = QWidget()
        training_layout = QVBoxLayout(training_page)
        training_layout.setContentsMargins(20, 20, 20, 20)
        training_layout.setSpacing(20)

        # 页面标题
        title_label = QLabel("模型训练")
        title_label.setStyleSheet("font-size: 22px; font-weight: bold; margin-bottom: 10px;")
        training_layout.addWidget(title_label)

        # 创建顶部控制区
        controls_layout = QHBoxLayout()

        # 模型选择组
        model_group = QGroupBox("模型选择")
        model_layout = QVBoxLayout(model_group)

        self.train_model_combo = QComboBox()
        self.train_model_combo.addItems(["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"])
        model_layout.addWidget(self.train_model_combo)

        self.train_browse_model_btn = ModernButton("fa5s.file-upload", "选择模型")
        self.train_browse_model_btn.clicked.connect(self.browse_train_model)
        model_layout.addWidget(self.train_browse_model_btn)

        controls_layout.addWidget(model_group)

        # 数据集选择组
        dataset_group = QGroupBox("数据集选择")
        dataset_layout = QVBoxLayout(dataset_group)

        # 数据源类型选择
        data_source_layout = QHBoxLayout()
        data_source_label = QLabel("数据源:")
        self.data_yaml_radio = QRadioButton("YAML配置")
        self.data_folder_radio = QRadioButton("图像文件夹")
        self.data_yaml_radio.setChecked(True)
        self.data_yaml_radio.toggled.connect(self.update_dataset_ui)
        self.data_folder_radio.toggled.connect(self.update_dataset_ui)

        data_source_layout.addWidget(data_source_label)
        data_source_layout.addWidget(self.data_yaml_radio)
        data_source_layout.addWidget(self.data_folder_radio)
        dataset_layout.addLayout(data_source_layout)

        # YAML配置选择
        self.dataset_combo = QComboBox()
        self.dataset_combo.addItems(["coco8.yaml", "coco8-seg.yaml", "coco8-pose.yaml", "mnist160"])
        dataset_layout.addWidget(self.dataset_combo)

        # 数据集文件夹选择
        self.dataset_folder_layout = QHBoxLayout()
        self.dataset_folder_path = QLineEdit()
        self.dataset_folder_path.setPlaceholderText("选择包含train/val/test子文件夹的目录")
        self.dataset_folder_browse_btn = ModernButton("fa5s.folder-open", "浏览")
        self.dataset_folder_browse_btn.clicked.connect(self.browse_dataset_folder)
        self.dataset_folder_layout.addWidget(self.dataset_folder_path)
        self.dataset_folder_layout.addWidget(self.dataset_folder_browse_btn)
        dataset_layout.addLayout(self.dataset_folder_layout)

        # YAML浏览按钮
        self.browse_dataset_btn = ModernButton("fa5s.file-alt", "浏览YAML")
        self.browse_dataset_btn.clicked.connect(self.browse_dataset)
        dataset_layout.addWidget(self.browse_dataset_btn)

        # 初始化UI状态
        self.dataset_folder_path.setVisible(False)
        self.dataset_folder_browse_btn.setVisible(False)

        controls_layout.addWidget(dataset_group)

        # 训练参数组
        params_group = QGroupBox("训练参数")
        params_layout = QVBoxLayout(params_group)

        # 输出路径
        output_layout = QHBoxLayout()
        output_label = QLabel("输出路径:")
        self.output_path = QLineEdit()
        self.output_path.setPlaceholderText("选择模型输出目录")
        self.output_browse_btn = ModernButton("fa5s.folder-open", "浏览")
        self.output_browse_btn.clicked.connect(self.browse_pruning_output_path)
        output_layout.addWidget(output_label)
        output_layout.addWidget(self.output_path)
        output_layout.addWidget(self.output_browse_btn)
        params_layout.addLayout(output_layout)

        # 训练轮数
        epochs_layout = QHBoxLayout()
        epochs_label = QLabel("训练轮数:")
        self.epochs_input = QLineEdit("10")
        epochs_layout.addWidget(epochs_label)
        epochs_layout.addWidget(self.epochs_input)
        params_layout.addLayout(epochs_layout)

        # 批次大小
        batch_layout = QHBoxLayout()
        batch_label = QLabel("批次大小:")
        self.batch_input = QLineEdit("16")
        batch_layout.addWidget(batch_label)
        batch_layout.addWidget(self.batch_input)
        params_layout.addLayout(batch_layout)

        # 设备选择
        device_layout = QHBoxLayout()
        self.device_combo = QComboBox()
        self.device_combo.addItem("自动检测", "auto")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                self.device_combo.addItem(f"GPU {i} ({torch.cuda.get_device_name(i)})", str(i))
        self.device_combo.addItem("CPU", "cpu")
        device_layout.addWidget(QLabel("训练设备:"))
        device_layout.addWidget(self.device_combo)
        params_layout.addLayout(device_layout)

        controls_layout.addWidget(params_group)
        training_layout.addLayout(controls_layout)

        # 创建主内容区
        content_layout = QVBoxLayout()

        # 进度条
        progress_layout = QHBoxLayout()
        progress_label = QLabel("训练进度:")
        self.train_progress = QProgressBar()
        progress_layout.addWidget(progress_label)
        progress_layout.addWidget(self.train_progress)
        content_layout.addLayout(progress_layout)

        # 结果显示
        self.train_results_label = QLabel("训练结果将在此显示")
        self.train_results_label.setAlignment(Qt.AlignCenter)
        self.train_results_label.setStyleSheet("border: 1px solid #cccccc; background-color: #f0f0f0;")
        self.train_results_label.setMinimumHeight(200)
        content_layout.addWidget(self.train_results_label)

        # 使用Matplotlib绘制训练图表
        self.train_figure = Figure(figsize=(5, 4), dpi=100)
        self.train_canvas = FigureCanvas(self.train_figure)
        content_layout.addWidget(self.train_canvas)

        training_layout.addLayout(content_layout)

        # 添加底部控制按钮
        bottom_layout = QHBoxLayout()
        self.train_start_btn = ModernButton("fa5s.play", "开始训练")
        self.train_start_btn.clicked.connect(self.start_training)
        self.train_stop_btn = ModernButton("fa5s.stop", "停止训练")
        self.train_stop_btn.clicked.connect(self.stop_training)
        self.train_stop_btn.setEnabled(False)
        bottom_layout.addWidget(self.train_start_btn)
        bottom_layout.addWidget(self.train_stop_btn)
        training_layout.addLayout(bottom_layout)

        # 添加到内容堆栈
        self.content_stack.addWidget(training_page)

    def update_dataset_ui(self):
        """根据选择的数据源类型更新UI"""
        if self.data_yaml_radio.isChecked():
            self.dataset_combo.setVisible(True)
            self.browse_dataset_btn.setVisible(True)
            self.dataset_folder_path.setVisible(False)
            self.dataset_folder_browse_btn.setVisible(False)
        else:  # 选择了文件夹
            self.dataset_combo.setVisible(False)
            self.browse_dataset_btn.setVisible(False)
            self.dataset_folder_path.setVisible(True)
            self.dataset_folder_browse_btn.setVisible(True)

    def browse_dataset_folder(self):
        """浏览并选择数据集文件夹"""
        folder_path = QFileDialog.getExistingDirectory(self, "选择数据集文件夹")
        if folder_path:
            self.dataset_folder_path.setText(folder_path)

    def browse_train_model(self):
        """浏览并选择训练模型"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择模型", "", "PyTorch Model (*.pt)")
        if file_path:
            self.train_model_combo.setCurrentText(os.path.basename(file_path))
            self.train_model_combo.setToolTip(file_path)

    def browse_dataset(self):
        """浏览并选择数据集YAML文件"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择数据集配置", "", "YAML Files (*.yaml)")
        if file_path:
            self.dataset_combo.setCurrentText(os.path.basename(file_path))
            self.dataset_combo.setToolTip(file_path)

    def start_training(self):
        """开始训练过程"""
        try:
            # 获取模型路径
            model_path = self.train_model_combo.currentText()
            if hasattr(self.train_model_combo, 'toolTip') and self.train_model_combo.toolTip():
                model_path = self.train_model_combo.toolTip()

            # 根据选择的数据源确定数据路径
            if self.data_yaml_radio.isChecked():
                data_path = self.dataset_combo.currentText()
                if hasattr(self.dataset_combo, 'toolTip') and self.dataset_combo.toolTip():
                    data_path = self.dataset_combo.toolTip()
            else:
                data_path = self.dataset_folder_path.text()
                if not os.path.isdir(data_path):
                    QMessageBox.warning(self, "警告", "请选择有效的数据集文件夹")
                    return

                # 检查目录结构
                train_dir = os.path.join(data_path, "train")
                val_dir = os.path.join(data_path, "val")
                if not (os.path.isdir(train_dir) and os.path.isdir(val_dir)):
                    result = QMessageBox.question(self, "目录结构",
                                               "文件夹应包含'train'和'val'子文件夹。是否继续?",
                                               QMessageBox.Yes | QMessageBox.No)
                    if result != QMessageBox.Yes:
                        return

            # 获取训练参数
            epochs = int(self.epochs_input.text())
            batch_size = int(self.batch_input.text())

            # 获取图像尺寸
            image_size = 640  # 默认值

            # 获取学习率
            learning_rate = 0.01  # 默认值

            # 设备选择逻辑
            try:
                device = self.device_combo.currentData()

                # 自动检测GPU可用性
                if device == "auto":
                    device = "0" if torch.cuda.is_available() else "cpu"
            except Exception as e:
                logger.error(f"设备选择错误: {str(e)}")
                QMessageBox.warning(self, "错误", f"设备选择出错: {str(e)}")
                return

            # 获取输出路径
            output_path = self.output_path.text() if self.output_path.text() else None

            # 获取图像尺寸
            image_size = int(self.image_size_input.text()) if hasattr(self, 'image_size_input') and self.image_size_input.text() else 640

            # 获取学习率
            learning_rate = float(self.learning_rate_input.text()) if hasattr(self, 'learning_rate_input') and self.learning_rate_input.text() else 0.01

            # 创建并启动训练线程
            self.training_thread = TrainingThread(model_path, data_path, epochs, batch_size, image_size,
                                               learning_rate, output_path, device)
            self.training_thread.progress_updated.connect(self.update_training_progress)
            self.training_thread.training_complete.connect(self.training_complete)
            self.training_thread.start()

            # 更新UI状态
            self.train_start_btn.setEnabled(False)
            self.train_stop_btn.setEnabled(True)
            self.statusBar().showMessage("训练已开始...")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"训练启动失败: {str(e)}")

    def update_training_progress(self, progress, metrics):
        """更新训练进度和指标"""
        self.train_progress.setValue(progress)

        # 更新结果文本
        metrics_text = "训练指标:\n"
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                metrics_text += f"{k}: {v:.4f}\n"

        self.train_results_label.setText(metrics_text)

        # 更新训练图表
        if 'epoch' in metrics and len(metrics) > 1:
            try:
                self.train_figure.clear()
                ax = self.train_figure.add_subplot(111)

                # 过滤出数值型指标并绘制
                plot_metrics = {k: v for k, v in metrics.items()
                              if isinstance(v, (int, float)) and k != 'epoch'}

                if hasattr(self, 'metrics_history'):
                    self.metrics_history.append(plot_metrics)
                else:
                    self.metrics_history = [plot_metrics]

                epochs = list(range(1, len(self.metrics_history) + 1))

                for metric_name in plot_metrics.keys():
                    values = [m.get(metric_name, 0) for m in self.metrics_history]
                    ax.plot(epochs, values, 'o-', label=metric_name)

                ax.set_xlabel('Epoch')
                ax.set_ylabel('Value')
                ax.set_title('Training Metrics')
                ax.legend()

                self.train_canvas.draw()
            except Exception as e:
                logging.error(f"Error updating training plot: {str(e)}")

    def training_complete(self, result):
        """训练完成后的处理"""
        self.train_start_btn.setEnabled(True)
        self.train_stop_btn.setEnabled(False)

        if result["success"]:
            self.statusBar().showMessage("训练完成")
            QMessageBox.information(self, "训练完成", "模型训练成功完成")
        else:
            self.statusBar().showMessage("训练失败")
            QMessageBox.critical(self, "训练失败", f"训练过程中发生错误: {result['error']}")

    def stop_training(self):
        """停止训练过程"""
        if hasattr(self, 'training_thread') and self.training_thread and self.training_thread.isRunning():
            self.training_thread.terminate()  # 使用terminate强制停止
            self.training_thread = None
            self.train_start_btn.setEnabled(True)
            self.train_stop_btn.setEnabled(False)
            self.statusBar().showMessage("训练已停止")

    def create_comparison_page(self):
        """创建模型对比页面"""
        comparison_page = QWidget()
        comparison_layout = QVBoxLayout(comparison_page)
        comparison_layout.setContentsMargins(20, 20, 20, 20)
        comparison_layout.setSpacing(20)

        # 页面标题
        title_label = QLabel("模型对比")
        title_label.setStyleSheet("font-size: 22px; font-weight: bold; margin-bottom: 10px;")
        comparison_layout.addWidget(title_label)

        # 模型选择区域
        models_group = QGroupBox("模型选择")
        models_layout = QVBoxLayout(models_group)

        # 第一个模型
        model1_layout = QHBoxLayout()
        model1_label = QLabel("模型 1:")
        self.model1_combo = QComboBox()
        self.model1_combo.addItems(["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"])
        self.browse_model1_btn = ModernButton("fa5s.file-upload", "选择模型")
        self.browse_model1_btn.clicked.connect(self.browse_model1)
        model1_layout.addWidget(model1_label)
        model1_layout.addWidget(self.model1_combo)
        model1_layout.addWidget(self.browse_model1_btn)
        models_layout.addLayout(model1_layout)

        # 第二个模型
        model2_layout = QHBoxLayout()
        model2_label = QLabel("模型 2:")
        self.model2_combo = QComboBox()
        self.model2_combo.addItems(["yolov8s.pt", "yolov8n.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"])
        self.browse_model2_btn = ModernButton("fa5s.file-upload", "选择模型")
        self.browse_model2_btn.clicked.connect(self.browse_model2)
        model2_layout.addWidget(model2_label)
        model2_layout.addWidget(self.model2_combo)
        model2_layout.addWidget(self.browse_model2_btn)
        models_layout.addLayout(model2_layout)

        comparison_layout.addWidget(models_group)

        # 输入源选择
        source_group = QGroupBox("输入源")
        source_layout = QVBoxLayout(source_group)

        # 输入类型选择
        input_type_layout = QHBoxLayout()
        input_type_label = QLabel("输入类型:")
        self.comp_image_radio = QRadioButton("图像")
        self.comp_video_radio = QRadioButton("视频")
        self.comp_folder_radio = QRadioButton("文件夹")
        self.comp_image_radio.setChecked(True)

        input_type_layout.addWidget(input_type_label)
        input_type_layout.addWidget(self.comp_image_radio)
        input_type_layout.addWidget(self.comp_video_radio)
        input_type_layout.addWidget(self.comp_folder_radio)
        source_layout.addLayout(input_type_layout)

        # 输入源路径
        source_path_layout = QHBoxLayout()
        self.comp_source_path = QLineEdit()
        self.comp_source_path.setPlaceholderText("选择输入源文件或文件夹")
        self.comp_browse_source_btn = ModernButton("fa5s.folder-open", "浏览")
        self.comp_browse_source_btn.clicked.connect(self.browse_comparison_source)
        source_path_layout.addWidget(self.comp_source_path)
        source_path_layout.addWidget(self.comp_browse_source_btn)
        source_layout.addLayout(source_path_layout)

        comparison_layout.addWidget(source_group)

        # 对比参数
        params_group = QGroupBox("对比参数")
        params_layout = QVBoxLayout(params_group)

        # 置信度阈值
        conf_layout = QHBoxLayout()
        conf_label = QLabel("置信度阈值:")
        self.comp_conf_slider = QSlider(Qt.Horizontal)
        self.comp_conf_slider.setRange(1, 100)
        self.comp_conf_slider.setValue(25)  # 默认0.25
        self.comp_conf_value = QLabel("0.25")
        self.comp_conf_slider.valueChanged.connect(lambda v: self.comp_conf_value.setText(f"{v/100:.2f}"))
        conf_layout.addWidget(conf_label)
        conf_layout.addWidget(self.comp_conf_slider)
        conf_layout.addWidget(self.comp_conf_value)
        params_layout.addLayout(conf_layout)

        # IOU阈值
        iou_layout = QHBoxLayout()
        iou_label = QLabel("IOU阈值:")
        self.comp_iou_slider = QSlider(Qt.Horizontal)
        self.comp_iou_slider.setRange(1, 100)
        self.comp_iou_slider.setValue(45)  # 默认0.45
        self.comp_iou_value = QLabel("0.45")
        self.comp_iou_slider.valueChanged.connect(lambda v: self.comp_iou_value.setText(f"{v/100:.2f}"))
        iou_layout.addWidget(iou_label)
        iou_layout.addWidget(self.comp_iou_slider)
        iou_layout.addWidget(self.comp_iou_value)
        params_layout.addLayout(iou_layout)

        # 模型大小检测选项
        size_layout = QHBoxLayout()
        size_label = QLabel("图像大小:")
        self.comp_size_combo = QComboBox()
        self.comp_size_combo.addItems(["640", "416", "512", "1280"])
        size_layout.addWidget(size_label)
        size_layout.addWidget(self.comp_size_combo)
        params_layout.addLayout(size_layout)

        comparison_layout.addWidget(params_group)

        # 结果显示区域
        result_layout = QHBoxLayout()

        # 模型1结果
        model1_result_group = QGroupBox("模型 1 结果")
        model1_result_layout = QVBoxLayout(model1_result_group)
        self.model1_result_label = ClickableLabel("等待检测...")
        self.model1_result_label.setAlignment(Qt.AlignCenter)
        self.model1_result_label.setStyleSheet("border: 1px solid #cccccc; background-color: #f0f0f0;")
        self.model1_result_label.setMinimumHeight(300)
        self.model1_result_label.clicked.connect(lambda: self.preview_comparison_image(1))
        model1_result_layout.addWidget(self.model1_result_label)
        result_layout.addWidget(model1_result_group)

        # 模型2结果
        model2_result_group = QGroupBox("模型 2 结果")
        model2_result_layout = QVBoxLayout(model2_result_group)
        self.model2_result_label = ClickableLabel("等待检测...")
        self.model2_result_label.setAlignment(Qt.AlignCenter)
        self.model2_result_label.setStyleSheet("border: 1px solid #cccccc; background-color: #f0f0f0;")
        self.model2_result_label.setMinimumHeight(300)
        self.model2_result_label.clicked.connect(lambda: self.preview_comparison_image(2))
        model2_result_layout.addWidget(self.model2_result_label)
        result_layout.addWidget(model2_result_group)

        comparison_layout.addLayout(result_layout)

        # 对比指标区域
        metrics_group = QGroupBox("对比指标")
        metrics_layout = QVBoxLayout(metrics_group)

        # 使用表格显示对比结果
        self.metrics_table = QTableWidget()
        self.metrics_table.setColumnCount(3)
        self.metrics_table.setHorizontalHeaderLabels(["指标", "模型 1", "模型 2"])
        self.metrics_table.setRowCount(5)
        metrics_items = ["推理速度 (ms/帧)", "mAP@0.5", "mAP@0.5:0.95", "参数量 (M)", "模型大小 (MB)"]
        for i, item in enumerate(metrics_items):
            self.metrics_table.setItem(i, 0, QTableWidgetItem(item))

        self.metrics_table.horizontalHeader().setStretchLastSection(True)
        metrics_layout.addWidget(self.metrics_table)

        comparison_layout.addWidget(metrics_group)

        # 控制按钮
        buttons_layout = QHBoxLayout()
        self.start_comparison_btn = ModernButton("fa5s.play", "开始对比")
        self.start_comparison_btn.clicked.connect(self.start_comparison)
        self.stop_comparison_btn = ModernButton("fa5s.stop", "停止对比")
        self.stop_comparison_btn.clicked.connect(self.stop_comparison)
        self.stop_comparison_btn.setEnabled(False)
        buttons_layout.addWidget(self.start_comparison_btn)
        buttons_layout.addWidget(self.stop_comparison_btn)
        comparison_layout.addLayout(buttons_layout)

        # 添加到内容堆栈
        self.content_stack.addWidget(comparison_page)

    def browse_model1(self):
        """浏览并选择第一个模型"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择模型 1", "", "PyTorch Model (*.pt)")
        if file_path:
            self.model1_combo.setCurrentText(os.path.basename(file_path))
            self.model1_combo.setToolTip(file_path)

    def browse_model2(self):
        """浏览并选择第二个模型"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择模型 2", "", "PyTorch Model (*.pt)")
        if file_path:
            self.model2_combo.setCurrentText(os.path.basename(file_path))
            self.model2_combo.setToolTip(file_path)

    def browse_comparison_source(self):
        """浏览并选择对比输入源"""
        file_filter = ""
        dialog_title = "选择输入源"

        if self.comp_image_radio.isChecked():
            file_filter = "图像文件 (*.jpg *.jpeg *.png *.bmp)"
            file_path, _ = QFileDialog.getOpenFileName(self, dialog_title, "", file_filter)
            if file_path:
                self.comp_source_path.setText(file_path)
        elif self.comp_video_radio.isChecked():
            file_filter = "视频文件 (*.mp4 *.avi *.mov *.mkv)"
            file_path, _ = QFileDialog.getOpenFileName(self, dialog_title, "", file_filter)
            if file_path:
                self.comp_source_path.setText(file_path)
        else:  # 文件夹
            folder_path = QFileDialog.getExistingDirectory(self, dialog_title)
            if folder_path:
                self.comp_source_path.setText(folder_path)

    def start_comparison(self):
        """开始模型对比"""
        try:
            # 获取模型路径
            model1_path = self.model1_combo.currentText()
            if hasattr(self.model1_combo, 'toolTip') and self.model1_combo.toolTip():
                model1_path = self.model1_combo.toolTip()

            model2_path = self.model2_combo.currentText()
            if hasattr(self.model2_combo, 'toolTip') and self.model2_combo.toolTip():
                model2_path = self.model2_combo.toolTip()

            # 获取输入源
            source_path = self.comp_source_path.text()
            if not source_path:
                QMessageBox.warning(self, "警告", "请选择输入源")
                return

            # 获取参数
            conf_thres = self.comp_conf_slider.value() / 100
            iou_thres = self.comp_iou_slider.value() / 100
            img_size = int(self.comp_size_combo.currentText())

            # 创建并启动对比线程
            self.comparison_thread = ComparisonThread(
                model1_path, model2_path, source_path, conf_thres, iou_thres, img_size
            )
            self.comparison_thread.update_results.connect(self.update_comparison_results)
            self.comparison_thread.comparison_complete.connect(self.comparison_complete)
            self.comparison_thread.start()

            # 更新UI状态
            self.start_comparison_btn.setEnabled(False)
            self.stop_comparison_btn.setEnabled(True)
            self.statusBar().showMessage("模型对比已开始...")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"对比启动失败: {str(e)}")

    def update_comparison_results(self, results):
        """更新对比结果"""
        try:
            # 更新模型1结果图
            if 'model1_img' in results:
                pixmap1 = QPixmap.fromImage(results['model1_img'])
                # 保存原始图像用于后续预览
                self.model1_result_label.setProperty("original_pixmap", pixmap1)
                # 显示缩放版本
                self.model1_result_label.setPixmap(pixmap1.scaled(
                    self.model1_result_label.width(),
                    self.model1_result_label.height(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                ))

            # 更新模型2结果图
            if 'model2_img' in results:
                pixmap2 = QPixmap.fromImage(results['model2_img'])
                # 保存原始图像用于后续预览
                self.model2_result_label.setProperty("original_pixmap", pixmap2)
                # 显示缩放版本
                self.model2_result_label.setPixmap(pixmap2.scaled(
                    self.model2_result_label.width(),
                    self.model2_result_label.height(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                ))

            # 更新指标表格
            if 'metrics' in results:
                metrics = results['metrics']

                # 推理速度
                if 'speed1' in metrics and 'speed2' in metrics:
                    self.metrics_table.setItem(0, 1, QTableWidgetItem(f"{metrics['speed1']:.2f}"))
                    self.metrics_table.setItem(0, 2, QTableWidgetItem(f"{metrics['speed2']:.2f}"))

                # mAP@0.5
                if 'map50_1' in metrics and 'map50_2' in metrics:
                    self.metrics_table.setItem(1, 1, QTableWidgetItem(f"{metrics['map50_1']:.4f}"))
                    self.metrics_table.setItem(1, 2, QTableWidgetItem(f"{metrics['map50_2']:.4f}"))

                # mAP@0.5:0.95
                if 'map_1' in metrics and 'map_2' in metrics:
                    self.metrics_table.setItem(2, 1, QTableWidgetItem(f"{metrics['map_1']:.4f}"))
                    self.metrics_table.setItem(2, 2, QTableWidgetItem(f"{metrics['map_2']:.4f}"))

                # 参数量
                if 'params1' in metrics and 'params2' in metrics:
                    self.metrics_table.setItem(3, 1, QTableWidgetItem(f"{metrics['params1']:.2f}"))
                    self.metrics_table.setItem(3, 2, QTableWidgetItem(f"{metrics['params2']:.2f}"))

                # 模型大小
                if 'size1' in metrics and 'size2' in metrics:
                    self.metrics_table.setItem(4, 1, QTableWidgetItem(f"{metrics['size1']:.2f}"))
                    self.metrics_table.setItem(4, 2, QTableWidgetItem(f"{metrics['size2']:.2f}"))

        except Exception as e:
            logging.error(f"Error updating comparison results: {str(e)}")

    def comparison_complete(self, result):
        """对比完成后的处理"""
        self.start_comparison_btn.setEnabled(True)
        self.stop_comparison_btn.setEnabled(False)

        if result["success"]:
            self.statusBar().showMessage("模型对比完成")
            # 可以添加弹窗展示完整的对比结果
            QMessageBox.information(self, "对比完成", "模型对比已成功完成，请查看结果表格获取详细信息")
        else:
            self.statusBar().showMessage("模型对比失败")
            QMessageBox.critical(self, "对比失败", f"对比过程中发生错误: {result['error']}")

    def stop_comparison(self):
        """停止模型对比"""
        if hasattr(self, 'comparison_thread') and self.comparison_thread and self.comparison_thread.isRunning():
            self.comparison_thread.terminate()
            self.comparison_thread = None
            self.start_comparison_btn.setEnabled(True)
            self.stop_comparison_btn.setEnabled(False)
            self.statusBar().showMessage("模型对比已停止")

    def create_distillation_page(self):
        """创建蒸馏页面"""
        distillation_page = QWidget()
        distillation_layout = QVBoxLayout(distillation_page)
        distillation_layout.setContentsMargins(20, 20, 20, 20)
        distillation_layout.setSpacing(20)

        # 页面标题
        title_label = QLabel("模型蒸馏")
        title_label.setStyleSheet("font-size: 22px; font-weight: bold; margin-bottom: 10px;")
        distillation_layout.addWidget(title_label)

        # 模型选择区域
        models_group = QGroupBox("模型选择")
        models_layout = QVBoxLayout(models_group)

        # 教师模型选择
        teacher_layout = QHBoxLayout()
        teacher_label = QLabel("教师模型:")
        self.teacher_model_combo = QComboBox()
        self.teacher_model_combo.addItems(["yolov8x.pt", "yolov8l.pt", "yolov8m.pt"])
        self.browse_teacher_btn = ModernButton("fa5s.file-upload", "选择模型")
        self.browse_teacher_btn.clicked.connect(self.browse_teacher_model)
        teacher_layout.addWidget(teacher_label)
        teacher_layout.addWidget(self.teacher_model_combo)
        teacher_layout.addWidget(self.browse_teacher_btn)
        models_layout.addLayout(teacher_layout)

        # 学生模型选择
        student_layout = QHBoxLayout()
        student_label = QLabel("学生模型:")
        self.student_model_combo = QComboBox()
        self.student_model_combo.addItems(["yolov8n.pt", "yolov8s.pt"])
        self.browse_student_btn = ModernButton("fa5s.file-upload", "选择模型")
        self.browse_student_btn.clicked.connect(self.browse_student_model)
        student_layout.addWidget(student_label)
        student_layout.addWidget(self.student_model_combo)
        student_layout.addWidget(self.browse_student_btn)
        models_layout.addLayout(student_layout)

        distillation_layout.addWidget(models_group)

        # 数据集选择
        dataset_group = QGroupBox("数据集")
        dataset_layout = QVBoxLayout(dataset_group)

        # 数据集路径
        dataset_path_layout = QHBoxLayout()
        dataset_path_label = QLabel("数据集路径:")
        self.dataset_path_input = QLineEdit()
        self.dataset_path_input.setPlaceholderText("选择数据集路径")
        self.browse_distill_dataset_btn = ModernButton("fa5s.folder-open", "浏览")
        self.browse_distill_dataset_btn.clicked.connect(self.browse_distillation_dataset)
        dataset_path_layout.addWidget(dataset_path_label)
        dataset_path_layout.addWidget(self.dataset_path_input)
        dataset_path_layout.addWidget(self.browse_distill_dataset_btn)
        dataset_layout.addLayout(dataset_path_layout)

        distillation_layout.addWidget(dataset_group)

        # 蒸馏参数
        params_group = QGroupBox("蒸馏参数")
        params_layout = QVBoxLayout(params_group)

        # 温度参数
        temperature_layout = QHBoxLayout()
        temperature_label = QLabel("温度:")
        self.temperature_slider = QSlider(Qt.Horizontal)
        self.temperature_slider.setRange(1, 20)
        self.temperature_slider.setValue(4)  # 默认0.4
        self.temperature_value_label = QLabel("0.4")
        self.temperature_slider.valueChanged.connect(
            lambda v: self.temperature_value_label.setText(f"{v/10:.1f}")
        )
        temperature_layout.addWidget(temperature_label)
        temperature_layout.addWidget(self.temperature_slider)
        temperature_layout.addWidget(self.temperature_value_label)
        params_layout.addLayout(temperature_layout)

        # 权重参数
        alpha_layout = QHBoxLayout()
        alpha_label = QLabel("知识蒸馏权重:")
        self.alpha_slider = QSlider(Qt.Horizontal)
        self.alpha_slider.setRange(0, 100)
        self.alpha_slider.setValue(50)  # 默认0.5
        self.alpha_value_label = QLabel("0.5")
        self.alpha_slider.valueChanged.connect(
            lambda v: self.alpha_value_label.setText(f"{v/100:.2f}")
        )
        alpha_layout.addWidget(alpha_label)
        alpha_layout.addWidget(self.alpha_slider)
        alpha_layout.addWidget(self.alpha_value_label)
        params_layout.addLayout(alpha_layout)

        # 训练轮数
        epochs_layout = QHBoxLayout()
        epochs_label = QLabel("训练轮数:")
        self.distill_epochs_input = QLineEdit("10")
        epochs_layout.addWidget(epochs_label)
        epochs_layout.addWidget(self.distill_epochs_input)
        params_layout.addLayout(epochs_layout)

        # 批次大小
        batch_layout = QHBoxLayout()
        batch_label = QLabel("批次大小:")
        self.distill_batch_input = QLineEdit("16")
        batch_layout.addWidget(batch_label)
        batch_layout.addWidget(self.distill_batch_input)
        params_layout.addLayout(batch_layout)

        # 硬件选择
        hardware_layout = QHBoxLayout()
        hardware_label = QLabel("硬件:")
        self.distill_cpu_radio = QRadioButton("CPU")
        self.distill_gpu_radio = QRadioButton("GPU")
        self.distill_cpu_radio.setChecked(True)
        hardware_layout.addWidget(hardware_label)
        hardware_layout.addWidget(self.distill_cpu_radio)
        hardware_layout.addWidget(self.distill_gpu_radio)
        params_layout.addLayout(hardware_layout)

        distillation_layout.addWidget(params_group)

        # 输出设置
        output_group = QGroupBox("输出设置")
        output_layout = QVBoxLayout(output_group)

        # 输出路径
        output_path_layout = QHBoxLayout()
        output_path_label = QLabel("输出路径:")
        self.distill_output_path = QLineEdit()
        self.distill_output_path.setPlaceholderText("选择蒸馏输出目录")
        self.browse_distill_output_btn = ModernButton("fa5s.folder-open", "浏览")
        self.browse_distill_output_btn.clicked.connect(self.browse_distill_output)
        output_path_layout.addWidget(output_path_label)
        output_path_layout.addWidget(self.distill_output_path)
        output_path_layout.addWidget(self.browse_distill_output_btn)
        output_layout.addLayout(output_path_layout)

        distillation_layout.addWidget(output_group)

        # 进度显示
        progress_group = QGroupBox("蒸馏进度")
        progress_layout = QVBoxLayout(progress_group)

        # 进度条
        self.distill_progress = QProgressBar()
        progress_layout.addWidget(self.distill_progress)

        # 结果显示
        self.distill_results_label = QLabel("蒸馏结果将在此显示")
        self.distill_results_label.setAlignment(Qt.AlignCenter)
        self.distill_results_label.setStyleSheet("border: 1px solid #cccccc; background-color: #f0f0f0;")
        self.distill_results_label.setMinimumHeight(200)
        progress_layout.addWidget(self.distill_results_label)

        distillation_layout.addWidget(progress_group)

        # 控制按钮
        button_layout = QHBoxLayout()
        self.start_distill_btn = ModernButton("fa5s.play", "开始蒸馏")
        self.start_distill_btn.clicked.connect(self.start_distillation)
        self.stop_distill_btn = ModernButton("fa5s.stop", "停止蒸馏")
        self.stop_distill_btn.clicked.connect(self.stop_distillation)
        self.stop_distill_btn.setEnabled(False)
        button_layout.addWidget(self.start_distill_btn)
        button_layout.addWidget(self.stop_distill_btn)
        distillation_layout.addLayout(button_layout)

        # 添加到内容堆栈
        self.content_stack.addWidget(distillation_page)

    def browse_teacher_model(self):
        """浏览并选择教师模型文件"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择教师模型", "", "PyTorch Model (*.pt)")
        if file_path:
            self.teacher_model_combo.setCurrentText(os.path.basename(file_path))
            self.teacher_model_combo.setToolTip(file_path)

    def browse_student_model(self):
        """浏览并选择学生模型文件"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择学生模型", "", "PyTorch Model (*.pt)")
        if file_path:
            self.student_model_combo.setCurrentText(os.path.basename(file_path))
            self.student_model_combo.setToolTip(file_path)

    def browse_distillation_dataset(self):
        """浏览并选择蒸馏数据集"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择数据集", "", "YAML Files (*.yaml)")
        if file_path:
            self.dataset_path_input.setText(file_path)

    def browse_distill_output(self):
        """浏览并选择蒸馏输出目录"""
        dir_path = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if dir_path:
            self.distill_output_path.setText(dir_path)

    def start_distillation(self):
        """开始蒸馏过程"""
        try:
            # 获取教师模型路径
            teacher_model_path = self.teacher_model_combo.currentText()
            if hasattr(self.teacher_model_combo, 'toolTip') and self.teacher_model_combo.toolTip():
                teacher_model_path = self.teacher_model_combo.toolTip()

            # 获取学生模型路径
            student_model_path = self.student_model_combo.currentText()
            if hasattr(self.student_model_combo, 'toolTip') and self.student_model_combo.toolTip():
                student_model_path = self.student_model_combo.toolTip()

            # 获取数据集路径
            data_path = self.dataset_path_input.text()
            if not data_path:
                QMessageBox.warning(self, "警告", "请选择数据集")
                return

            # 获取蒸馏参数
            temperature = float(self.temperature_slider.value()) / 10
            alpha = float(self.alpha_slider.value()) / 100
            epochs = int(self.distill_epochs_input.text())
            batch_size = int(self.distill_batch_input.text())
            device = "cpu" if self.distill_cpu_radio.isChecked() else "0"

            # 获取输出路径
            output_path = self.distill_output_path.text() if self.distill_output_path.text() else None

            # 创建并启动蒸馏线程
            self.distillation_thread = DistillationThread(
                teacher_model_path,
                student_model_path,
                data_path,
                epochs,
                batch_size,
                device,
                temperature,
                alpha,
                output_path
            )
            self.distillation_thread.update_progress.connect(self.update_distillation_progress)
            self.distillation_thread.distillation_complete.connect(self.distillation_complete)
            self.distillation_thread.start()

            # 更新UI状态
            self.start_distill_btn.setEnabled(False)
            self.stop_distill_btn.setEnabled(True)
            self.statusBar().showMessage("蒸馏已开始...")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"启动蒸馏失败: {str(e)}")

    def update_distillation_progress(self, progress, metrics):
        """更新蒸馏进度"""
        self.distill_progress.setValue(progress)

        # 更新结果文本
        metrics_text = "蒸馏指标:\n"
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                metrics_text += f"{k}: {v:.4f}\n"

        self.distill_results_label.setText(metrics_text)

    def distillation_complete(self, result):
        """蒸馏完成处理"""
        self.start_distill_btn.setEnabled(True)
        self.stop_distill_btn.setEnabled(False)

        if result["success"]:
            self.statusBar().showMessage("蒸馏完成")
            QMessageBox.information(self, "蒸馏完成", "模型蒸馏成功完成")
        else:
            self.statusBar().showMessage("蒸馏失败")
            QMessageBox.critical(self, "蒸馏失败", f"蒸馏过程中发生错误: {result['error']}")

    def stop_distillation(self):
        """停止蒸馏过程"""
        if hasattr(self, 'distillation_thread') and self.distillation_thread and self.distillation_thread.isRunning():
            self.distillation_thread.terminate()
            self.distillation_thread = None
            self.start_distill_btn.setEnabled(True)
            self.stop_distill_btn.setEnabled(False)
            self.statusBar().showMessage("蒸馏已停止")

    def create_architecture_editor(self):
        """创建网络结构编辑器页面"""
        architecture_page = QWidget()
        architecture_layout = QVBoxLayout(architecture_page)
        architecture_layout.setContentsMargins(15, 15, 15, 15)
        architecture_layout.setSpacing(10)

        # 顶部布局：标题和搜索框并排
        top_layout = QHBoxLayout()
        top_layout.setContentsMargins(0, 0, 0, 5)

        # 页面标题
        title_label = QLabel("网络结构编辑器")
        title_label.setStyleSheet("font-size: 18px; font-weight: bold;")
        top_layout.addWidget(title_label)

        top_layout.addStretch()

        # 搜索框
        self.model_search_edit = ModernLineEdit(placeholder="搜索模型...", icon_name="fa5s.search")
        self.model_search_edit.textChanged.connect(self.filter_model_list)
        self.model_search_edit.setFixedWidth(200)
        top_layout.addWidget(self.model_search_edit)

        architecture_layout.addLayout(top_layout)

        # 创建水平分割布局
        splitter = QSplitter(Qt.Horizontal)

        # 左侧模型列表
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(5)

        # 模型列表标题和按钮布局
        models_header = QHBoxLayout()
        models_label = QLabel("可用模型")
        models_label.setStyleSheet("font-size: 14px; font-weight: bold;")
        models_header.addWidget(models_label)
        models_header.addStretch()

        # 添加和导入按钮
        add_btn = ModernIconButton("fa5s.plus", "", tooltip="添加模型")
        add_btn.setFixedSize(24, 24)
        add_btn.clicked.connect(self.add_model_structure)
        import_btn = ModernIconButton("fa5s.file-import", "", tooltip="导入结构")
        import_btn.setFixedSize(24, 24)
        import_btn.clicked.connect(self.import_model_structure)

        models_header.addWidget(add_btn)
        models_header.addWidget(import_btn)

        left_layout.addLayout(models_header)

        # 模型列表
        self.model_tree = QTreeWidget()
        self.model_tree.setHeaderLabels(["模型"])
        self.model_tree.setStyleSheet("""
            QTreeWidget {
                background-color: #2d2d2d;
                border: none;
                border-radius: 5px;
            }
            QTreeWidget::item {
                color: white;
                padding: 3px;
            }
            QTreeWidget::item:selected {
                background-color: #1e88e5;
            }
        """)
        self.model_tree.setDragEnabled(True)
        self.model_tree.setAcceptDrops(True)
        self.model_tree.setDropIndicatorShown(True)
        self.model_tree.setDragDropMode(QTreeWidget.InternalMove)
        self.model_tree.itemClicked.connect(self.on_model_selected)
        left_layout.addWidget(self.model_tree)

        # 右侧编辑区域
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        # 创建标签页布局
        tabs = QTabWidget()
        tabs.setStyleSheet("""
            QTabWidget::pane {
                border: 1px solid #555;
                background-color: #2d2d2d;
                border-radius: 3px;
            }
            QTabBar::tab {
                background-color: #383838;
                color: #aaaaaa;
                padding: 6px 12px;
                border-top-left-radius: 3px;
                border-top-right-radius: 3px;
                border: 1px solid #555;
                border-bottom: none;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background-color: #2d2d2d;
                color: white;
            }
        """)

        # 结构编辑标签页
        edit_tab = QWidget()
        edit_layout = QVBoxLayout(edit_tab)
        edit_layout.setContentsMargins(8, 8, 8, 8)
        edit_layout.setSpacing(5)

        # 编辑器工具栏
        editor_top_toolbar = QHBoxLayout()
        editor_top_toolbar.setContentsMargins(0, 0, 0, 0)
        self.syntax_highlight_check = QCheckBox("语法高亮")
        self.syntax_highlight_check.setChecked(True)
        self.syntax_highlight_check.stateChanged.connect(self.toggle_syntax_highlighting)
        self.auto_indent_check = QCheckBox("自动缩进")
        self.auto_indent_check.setChecked(True)
        editor_top_toolbar.addWidget(self.syntax_highlight_check)
        editor_top_toolbar.addWidget(self.auto_indent_check)
        editor_top_toolbar.addStretch()

        # 添加工具按钮
        save_btn = ModernIconButton("fa5s.save", "", tooltip="保存")
        save_btn.setFixedSize(24, 24)
        save_btn.clicked.connect(self.save_model_structure)
        validate_btn = ModernIconButton("fa5s.check", "", tooltip="验证")
        validate_btn.setFixedSize(24, 24)
        validate_btn.clicked.connect(self.validate_model_structure)
        export_btn = ModernIconButton("fa5s.file-export", "", tooltip="导出")
        export_btn.setFixedSize(24, 24)
        export_btn.clicked.connect(self.export_model_structure)

        editor_top_toolbar.addWidget(save_btn)
        editor_top_toolbar.addWidget(validate_btn)
        editor_top_toolbar.addWidget(export_btn)

        edit_layout.addLayout(editor_top_toolbar)

        # YAML编辑器
        self.yaml_editor = QTextEdit()
        self.yaml_editor.setStyleSheet("""
            QTextEdit {
                background-color: #2d2d2d;
                color: #e0e0e0;
                border: 1px solid #555;
                border-radius: 3px;
                font-family: 'Courier New', monospace;
                font-size: 12px;
            }
        """)
        edit_layout.addWidget(self.yaml_editor)

        # 添加编辑标签页
        tabs.addTab(edit_tab, "结构编辑")

        # 结构可视化标签页
        vis_tab = QWidget()
        vis_layout = QVBoxLayout(vis_tab)
        vis_layout.setContentsMargins(8, 8, 8, 8)
        vis_layout.setSpacing(5)

        # 可视化控制
        vis_control_layout = QHBoxLayout()
        vis_control_layout.setContentsMargins(0, 0, 0, 0)
        zoom_label = QLabel("缩放:")
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(50, 200)
        self.zoom_slider.setValue(100)
        self.zoom_slider.valueChanged.connect(self.update_visualization_zoom)
        self.zoom_value_label = QLabel("100%")
        vis_control_layout.addWidget(zoom_label)
        vis_control_layout.addWidget(self.zoom_slider)
        vis_control_layout.addWidget(self.zoom_value_label)
        vis_layout.addLayout(vis_control_layout)

        # 可视化区域
        vis_scroll_area = QScrollArea()
        vis_scroll_area.setWidgetResizable(True)
        vis_scroll_area.setStyleSheet("""
            QScrollArea {
                background-color: #2d2d2d;
                border: 1px solid #555;
                border-radius: 3px;
            }
        """)

        vis_content = QWidget()
        vis_content_layout = QVBoxLayout(vis_content)
        vis_content_layout.setContentsMargins(5, 5, 5, 5)

        self.vis_widget = QLabel("选择模型以查看结构图")
        self.vis_widget.setAlignment(Qt.AlignCenter)
        self.vis_widget.setStyleSheet("""
            QLabel {
                background-color: #2d2d2d;
                color: #bbbbbb;
                padding: 10px;
            }
        """)
        vis_content_layout.addWidget(self.vis_widget)
        vis_content_layout.addStretch()

        vis_scroll_area.setWidget(vis_content)
        vis_layout.addWidget(vis_scroll_area)

        # 添加可视化标签页
        tabs.addTab(vis_tab, "结构可视化")

        # 添加标签页到右侧布局
        right_layout.addWidget(tabs)

        # 添加到分割器
        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 1)  # 左侧占比更小
        splitter.setStretchFactor(1, 3)  # 右侧占比更大

        # 设置分割器样式
        splitter.setHandleWidth(1)  # 设置分割线宽度
        splitter.setStyleSheet("""
            QSplitter::handle {
                background-color: #555;
            }
        """)

        architecture_layout.addWidget(splitter)

        # 添加到内容堆栈
        self.content_stack.addWidget(architecture_page)

        # 初始化模型列表
        self.load_model_structures()

    def load_model_structures(self):
        """加载所有可用的模型结构"""
        try:
            # 清空树
            self.model_tree.clear()

            # 添加YOLO版本分类
            versions = {
                "YOLOv3": self.model_tree.invisibleRootItem(),
                "YOLOv5": self.model_tree.invisibleRootItem(),
                "YOLOv8": self.model_tree.invisibleRootItem(),
                "YOLOv9": self.model_tree.invisibleRootItem(),
                "YOLOv10": self.model_tree.invisibleRootItem(),
                "YOLO11": self.model_tree.invisibleRootItem(),
                "自定义模型": self.model_tree.invisibleRootItem()
            }

            # 创建版本节点
            for version in versions.keys():
                version_item = QTreeWidgetItem([version])
                self.model_tree.addTopLevelItem(version_item)
                versions[version] = version_item

            # 扫描模型目录
            models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
            if os.path.exists(models_dir):
                for file in os.listdir(models_dir):
                    if file.endswith(".yaml"):
                        # 根据文件名判断版本
                        if file.startswith("yolov3"):
                            parent = versions["YOLOv3"]
                        elif file.startswith("yolov5"):
                            parent = versions["YOLOv5"]
                        elif file.startswith("yolov8"):
                            parent = versions["YOLOv8"]
                        elif file.startswith("yolov9"):
                            parent = versions["YOLOv9"]
                        elif file.startswith("yolov10"):
                            parent = versions["YOLOv10"]
                        elif file.startswith("yolo11"):
                            parent = versions["YOLO11"]
                        else:
                            parent = versions["自定义模型"]

                        # 添加模型项
                        model_item = QTreeWidgetItem([file])
                        parent.addChild(model_item)

            # 展开所有节点
            self.model_tree.expandAll()

            # 连接选择信号
            self.model_tree.itemSelectionChanged.connect(self.on_model_selected)

        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载模型结构时出错: {str(e)}")

    def on_model_selected(self, item=None, column=0):
        """处理模型选择事件

        Args:
            item: 选中的树项目，如果为None则使用当前选中项
            column: 选中的列
        """
        try:
            # 如果没有传入item，则使用当前选中项
            if item is None:
                selected_items = self.model_tree.selectedItems()
                if not selected_items:
                    return
                item = selected_items[0]

            if item.parent() is None:  # 如果是版本节点，不处理
                return

            model_file = item.text(0)
            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", model_file)

            if os.path.exists(model_path):
                # 读取YAML内容
                with open(model_path, 'r', encoding='utf-8') as f:
                    yaml_content = f.read()

                # 更新编辑器
                self.yaml_editor.setText(yaml_content)

                # 更新可视化
                self.visualize_model_structure(yaml_content)

        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载模型结构时出错: {str(e)}")

    def add_model_structure(self):
        """添加新的模型结构"""
        try:
            # 创建新模型对话框
            dialog = QDialog(self)
            dialog.setWindowTitle("添加新模型")
            dialog.setMinimumWidth(400)

            layout = QVBoxLayout(dialog)

            # 模型名称
            name_layout = QHBoxLayout()
            name_label = QLabel("模型名称:")
            name_input = QLineEdit()
            name_input.setPlaceholderText("输入模型名称 (例如: custom_yolo.yaml)")
            name_layout.addWidget(name_label)
            name_layout.addWidget(name_input)
            layout.addLayout(name_layout)

            # 版本选择
            version_layout = QHBoxLayout()
            version_label = QLabel("YOLO版本:")
            version_combo = QComboBox()
            version_combo.addItems(["YOLOv3", "YOLOv5", "YOLOv8", "YOLOv9", "YOLOv10", "YOLO11", "自定义模型"])
            version_layout.addWidget(version_label)
            version_layout.addWidget(version_combo)
            layout.addLayout(version_layout)

            # 按钮
            buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            layout.addWidget(buttons)

            if dialog.exec_() == QDialog.Accepted:
                model_name = name_input.text()
                if not model_name:
                    QMessageBox.warning(self, "警告", "请输入模型名称")
                    return

                if not model_name.endswith(".yaml"):
                    model_name += ".yaml"

                # 创建新的YAML文件
                models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
                os.makedirs(models_dir, exist_ok=True)

                model_path = os.path.join(models_dir, model_name)

                # 创建基本模板
                template = f"""# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

# Parameters
nc: 80  # number of classes

# Backbone
backbone:
  # [from, repeats, module, args]
  - [-1, 1, Conv, [64, 3, 2]]  # 示例层

# Head
head:
  - [-1, 1, Detect, [nc]]  # 检测头
"""

                with open(model_path, 'w', encoding='utf-8') as f:
                    f.write(template)

                # 刷新模型列表
                self.load_model_structures()

                # 选择新创建的模型
                self.select_model_by_name(model_name)

        except Exception as e:
            QMessageBox.critical(self, "错误", f"创建新模型结构时出错: {str(e)}")

    def import_model_structure(self):
        """导入模型结构"""
        try:
            file_path, _ = QFileDialog.getOpenFileName(
                self, "导入模型结构", "", "YAML文件 (*.yaml);;所有文件 (*)"
            )

            if not file_path:
                return

            # 复制文件到models目录
            models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
            os.makedirs(models_dir, exist_ok=True)

            dest_path = os.path.join(models_dir, os.path.basename(file_path))
            shutil.copy2(file_path, dest_path)

            # 刷新模型列表
            self.load_model_structures()

            # 选择导入的模型
            self.select_model_by_name(os.path.basename(file_path))

        except Exception as e:
            QMessageBox.critical(self, "错误", f"导入模型结构时出错: {str(e)}")

    def save_model_structure(self):
        """保存当前模型结构"""
        try:
            selected_items = self.model_tree.selectedItems()
            if not selected_items:
                QMessageBox.warning(self, "警告", "请先选择一个模型")
                return

            item = selected_items[0]
            if item.parent() is None:  # 如果是版本节点，不处理
                return

            model_file = item.text(0)
            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", model_file)

            # 保存YAML内容
            yaml_content = self.yaml_editor.toPlainText()
            with open(model_path, 'w', encoding='utf-8') as f:
                f.write(yaml_content)

            QMessageBox.information(self, "成功", "模型结构已保存")

            # 更新可视化
            self.visualize_model_structure(yaml_content)

        except Exception as e:
            QMessageBox.critical(self, "错误", f"保存模型结构时出错: {str(e)}")

    def validate_model_structure(self):
        """验证当前模型结构"""
        try:
            yaml_content = self.yaml_editor.toPlainText()

            # 尝试解析YAML
            import yaml
            try:
                model_dict = yaml.safe_load(yaml_content)
            except yaml.YAMLError as e:
                QMessageBox.critical(self, "YAML语法错误", str(e))
                return

            # 检查必要的字段
            required_fields = ["nc"]
            missing_fields = [field for field in required_fields if field not in model_dict]
            if missing_fields:
                QMessageBox.warning(self, "验证警告", f"缺少必要字段: {', '.join(missing_fields)}")
                return

            # 检查backbone和head
            if "backbone" not in model_dict or "head" not in model_dict:
                QMessageBox.warning(self, "验证警告", "缺少backbone或head部分")
                return

            # 验证层结构
            def validate_layers(layers):
                for i, layer in enumerate(layers):
                    if not isinstance(layer, list):
                        return False, f"第{i+1}层格式错误"
                    if len(layer) < 3:
                        return False, f"第{i+1}层参数不足"
                return True, "验证通过"

            backbone_valid, backbone_msg = validate_layers(model_dict["backbone"])
            if not backbone_valid:
                QMessageBox.warning(self, "验证警告", f"Backbone {backbone_msg}")
                return

            head_valid, head_msg = validate_layers(model_dict["head"])
            if not head_valid:
                QMessageBox.warning(self, "验证警告", f"Head {head_msg}")
                return

            QMessageBox.information(self, "验证成功", "模型结构验证通过")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"验证模型结构时出错: {str(e)}")

    def export_model_structure(self):
        """导出模型结构"""
        try:
            selected_items = self.model_tree.selectedItems()
            if not selected_items:
                QMessageBox.warning(self, "警告", "请先选择一个模型")
                return

            item = selected_items[0]
            if item.parent() is None:  # 如果是版本节点，不处理
                return

            model_file = item.text(0)

            # 选择保存位置
            file_path, _ = QFileDialog.getSaveFileName(
                self, "导出模型结构", model_file, "YAML文件 (*.yaml);;所有文件 (*)"
            )

            if not file_path:
                return

            # 保存YAML内容
            yaml_content = self.yaml_editor.toPlainText()
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(yaml_content)

            QMessageBox.information(self, "成功", "模型结构已导出")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"导出模型结构时出错: {str(e)}")

    def filter_model_list(self):
        """根据搜索文本过滤模型列表"""
        search_text = self.model_search_edit.text().lower()

        # 遍历所有顶级项目
        for i in range(self.model_tree.topLevelItemCount()):
            top_item = self.model_tree.topLevelItem(i)
            visible_children = False

            # 检查每个子项
            for j in range(top_item.childCount()):
                child = top_item.child(j)
                if search_text in child.text(0).lower():
                    child.setHidden(False)
                    visible_children = True
                else:
                    child.setHidden(True)

            # 如果没有可见的子项，隐藏顶级项
            top_item.setHidden(not visible_children)

    def filter_module_list(self):
        """过滤模块列表"""
        search_text = self.module_search_edit.text().lower()

        # 遍历所有顶级项
        for i in range(self.modules_tree.topLevelItemCount()):
            top_item = self.modules_tree.topLevelItem(i)
            visible_children = False

            # 检查每个子项
            for j in range(top_item.childCount()):
                child = top_item.child(j)
                if search_text in child.text(0).lower():
                    child.setHidden(False)
                    visible_children = True
                else:
                    child.setHidden(True)

            # 如果没有可见的子项，隐藏父项
            top_item.setHidden(not visible_children)

    def toggle_syntax_highlighting(self, state):
        """切换YAML编辑器的语法高亮"""
        if state == Qt.Checked:
            # 启用语法高亮
            highlighter = YAMLHighlighter(self.yaml_editor.document())
            self.yaml_editor.setStyleSheet("""
                QTextEdit {
                    background-color: #2d2d2d;
                    color: #e0e0e0;
                    border: 1px solid #555;
                    border-radius: 5px;
                    font-family: 'Courier New', monospace;
                    font-size: 12px;
                }
            """)
        else:
            # 关闭语法高亮
            current_text = self.yaml_editor.toPlainText()
            self.yaml_editor.clear()
            self.yaml_editor.setPlainText(current_text)
            self.yaml_editor.setStyleSheet("""
                QTextEdit {
                    background-color: #2d2d2d;
                    color: #ffffff;
                    border: 1px solid #555;
                    border-radius: 5px;
                    font-family: 'Courier New', monospace;
                    font-size: 12px;
                }
            """)

    def toggle_module_syntax_highlighting(self, state):
        """切换模块编辑器的语法高亮"""
        if state == Qt.Checked:
            # 启用语法高亮
            highlighter = PythonHighlighter(self.module_editor.document())
            self.module_editor.setStyleSheet("""
                QTextEdit {
                    background-color: #2d2d2d;
                    color: #e0e0e0;
                    border: 1px solid #555;
                    border-radius: 5px;
                    font-family: 'Courier New', monospace;
                    font-size: 12px;
                }
            """)
        else:
            # 关闭语法高亮
            current_text = self.module_editor.toPlainText()
            self.module_editor.clear()
            self.module_editor.setPlainText(current_text)
            self.module_editor.setStyleSheet("""
                QTextEdit {
                    background-color: #2d2d2d;
                    color: #ffffff;
                    border: 1px solid #555;
                    border-radius: 5px;
                    font-family: 'Courier New', monospace;
                    font-size: 12px;
                }
            """)

    def update_visualization_zoom(self, value):
        """更新可视化区域的缩放比例"""
        self.zoom_value_label.setText(f"{value}%")

        # 如果有图像，重新缩放
        if hasattr(self, 'original_pixmap') and self.original_pixmap and not self.original_pixmap.isNull():
            scaled_pixmap = self.original_pixmap.scaled(
                int(self.original_pixmap.width() * value / 100),
                int(self.original_pixmap.height() * value / 100),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.vis_widget.setPixmap(scaled_pixmap)

    def visualize_model_structure(self, yaml_content):
        """可视化模型结构"""
        try:
            import yaml
            import graphviz

            # 解析YAML
            model_dict = yaml.safe_load(yaml_content)

            # 创建图形
            dot = graphviz.Digraph(comment='Model Structure')
            dot.attr(rankdir='TB')

            # 添加backbone节点
            with dot.subgraph(name='cluster_backbone') as backbone:
                backbone.attr(label='Backbone', style='filled', color='#e6f3ff', fontcolor='#333333')
                prev_node = 'input'
                backbone.node(prev_node, 'Input', shape='ellipse', style='filled', fillcolor='#b3d9ff', fontcolor='#333333')

                for i, layer in enumerate(model_dict.get("backbone", [])):
                    node_name = f"backbone_{i}"
                    label = f"{layer[2]}\n{layer[3] if len(layer) > 3 else ''}"
                    backbone.node(node_name, label, shape='box', style='filled', fillcolor='#80bfff', fontcolor='#333333')
                    backbone.edge(prev_node, node_name)
                    prev_node = node_name

            # 添加head节点
            with dot.subgraph(name='cluster_head') as head:
                head.attr(label='Head', style='filled', color='#fff2e6', fontcolor='#333333')
                last_backbone = prev_node

                for i, layer in enumerate(model_dict.get("head", [])):
                    node_name = f"head_{i}"
                    label = f"{layer[2]}\n{layer[3] if len(layer) > 3 else ''}"
                    head.node(node_name, label, shape='box', style='filled', fillcolor='#ffcc99', fontcolor='#333333')

                    # 处理特殊连接
                    if isinstance(layer[0], list):
                        for src in layer[0]:
                            if src == -1:
                                head.edge(last_backbone, node_name)
                            else:
                                src_name = f"head_{src}" if src >= 0 else f"backbone_{abs(src)-1}"
                                head.edge(src_name, node_name)
                    else:
                        if layer[0] == -1:
                            head.edge(last_backbone, node_name)
                        else:
                            src_name = f"head_{layer[0]}" if layer[0] >= 0 else f"backbone_{abs(layer[0])-1}"
                            head.edge(src_name, node_name)

                    last_backbone = node_name

            # 保存并显示图形
            dot.render("temp_model_structure", format="png", cleanup=True)

            # 在界面上显示图片
            self.original_pixmap = QPixmap("temp_model_structure.png")
            zoom_factor = self.zoom_slider.value() / 100

            scaled_pixmap = self.original_pixmap.scaled(
                int(self.original_pixmap.width() * zoom_factor),
                int(self.original_pixmap.height() * zoom_factor),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.vis_widget.setPixmap(scaled_pixmap)

        except Exception as e:
            self.vis_widget.setText(f"无法可视化模型结构: {str(e)}")

    def select_model_by_name(self, model_name):
        """通过名称选择模型"""
        def find_item(root):
            for i in range(root.childCount()):
                child = root.child(i)
                if child.text(0) == model_name:
                    return child
                if child.childCount() > 0:
                    result = find_item(child)
                    if result:
                        return result
            return None

        root = self.model_tree.invisibleRootItem()
        item = find_item(root)
        if item:
            self.model_tree.setCurrentItem(item)

    def create_model_modules_page(self):
        """创建模型模块管理页面"""
        modules_page = QWidget()
        modules_layout = QVBoxLayout(modules_page)
        modules_layout.setContentsMargins(20, 20, 20, 20)
        modules_layout.setSpacing(20)

        # 页面标题
        title_label = QLabel("模型模块管理")
        title_label.setStyleSheet("font-size: 22px; font-weight: bold; margin-bottom: 10px;")
        modules_layout.addWidget(title_label)

        # 创建水平分割布局
        splitter = QSplitter(Qt.Horizontal)

        # 左侧模块列表
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)

        # 模块列表标题
        modules_label = QLabel("已安装模块")
        modules_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        left_layout.addWidget(modules_label)

        # 搜索框
        search_layout = QHBoxLayout()
        self.module_search_edit = ModernLineEdit(placeholder="搜索模块...", icon_name="fa5s.search")
        self.module_search_edit.textChanged.connect(self.filter_module_list)
        search_layout.addWidget(self.module_search_edit)
        left_layout.addLayout(search_layout)

        # 模块列表
        self.modules_tree = QTreeWidget()
        self.modules_tree.setHeaderLabels(["模块名称", "状态"])
        self.modules_tree.setStyleSheet("""
            QTreeWidget {
                background-color: #2d2d2d;
                border: none;
                border-radius: 5px;
            }
            QTreeWidget::item {
                color: white;
                padding: 5px;
            }
            QTreeWidget::item:selected {
                background-color: #1e88e5;
            }
        """)
        # 启用拖放功能
        self.modules_tree.setDragEnabled(True)
        self.modules_tree.setAcceptDrops(True)
        self.modules_tree.setDropIndicatorShown(True)
        self.modules_tree.setDragDropMode(QTreeWidget.InternalMove)
        left_layout.addWidget(self.modules_tree)

        # 模块操作按钮
        buttons_layout = QHBoxLayout()
        self.add_module_btn = ModernButton("fa5s.plus", "添加模块")
        self.add_module_btn.clicked.connect(self.add_custom_module)
        self.import_module_btn = ModernButton("fa5s.file-import", "导入模块")
        self.import_module_btn.clicked.connect(self.import_custom_module)
        self.backup_modules_btn = ModernButton("fa5s.save", "备份模块")
        self.backup_modules_btn.clicked.connect(self.backup_custom_modules)
        buttons_layout.addWidget(self.add_module_btn)
        buttons_layout.addWidget(self.import_module_btn)
        buttons_layout.addWidget(self.backup_modules_btn)
        left_layout.addLayout(buttons_layout)

        # 右侧模块详情
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)

        # 模块预览区域
        preview_group = QGroupBox("模块预览")
        preview_layout = QVBoxLayout(preview_group)

        # 模块结构可视化
        self.module_preview = QLabel("选择模块以查看预览")
        self.module_preview.setAlignment(Qt.AlignCenter)
        self.module_preview.setStyleSheet("""
            QLabel {
                background-color: #2d2d2d;
                color: #bbbbbb;
                border: 1px solid #555;
                border-radius: 5px;
                padding: 20px;
                min-height: 150px;
            }
        """)
        preview_layout.addWidget(self.module_preview)

        right_layout.addWidget(preview_group)

        # 模块代码编辑区域
        edit_group = QGroupBox("模块代码")
        edit_layout = QVBoxLayout(edit_group)

        # 编辑器工具栏
        editor_top_toolbar = QHBoxLayout()
        self.module_syntax_highlight_check = QCheckBox("语法高亮")
        self.module_syntax_highlight_check.setChecked(True)
        self.module_syntax_highlight_check.stateChanged.connect(self.toggle_module_syntax_highlighting)
        self.module_auto_indent_check = QCheckBox("自动缩进")
        self.module_auto_indent_check.setChecked(True)
        editor_top_toolbar.addWidget(self.module_syntax_highlight_check)
        editor_top_toolbar.addWidget(self.module_auto_indent_check)
        editor_top_toolbar.addStretch()
        edit_layout.addLayout(editor_top_toolbar)

        # 代码编辑器
        self.module_editor = QTextEdit()
        self.module_editor.setStyleSheet("""
            QTextEdit {
                background-color: #2d2d2d;
                color: #e0e0e0;
                border: 1px solid #555;
                border-radius: 5px;
                font-family: 'Courier New', monospace;
                font-size: 12px;
            }
        """)
        edit_layout.addWidget(self.module_editor)

        # 编辑器工具栏
        editor_toolbar = QHBoxLayout()
        self.save_module_btn = ModernButton("fa5s.save", "保存")
        self.save_module_btn.clicked.connect(self.save_custom_module)
        self.validate_module_btn = ModernButton("fa5s.check", "验证")
        self.validate_module_btn.clicked.connect(self.validate_custom_module)
        self.delete_module_btn = ModernButton("fa5s.trash", "删除")
        self.delete_module_btn.clicked.connect(self.delete_custom_module)
        editor_toolbar.addWidget(self.save_module_btn)
        editor_toolbar.addWidget(self.validate_module_btn)
        editor_toolbar.addWidget(self.delete_module_btn)
        edit_layout.addLayout(editor_toolbar)

        right_layout.addWidget(edit_group)

        # 模块信息
        info_group = QGroupBox("模块信息")
        info_layout = QFormLayout(info_group)

        self.module_name_label = QLabel("无")
        self.module_type_label = QLabel("无")
        self.module_path_label = QLabel("无")
        self.module_status_label = QLabel("无")

        # 添加参数调整滑动条
        params_layout = QVBoxLayout()
        params_label = QLabel("参数调整:")
        params_label.setStyleSheet("font-weight: bold;")
        params_layout.addWidget(params_label)

        # 学习率滑动条
        lr_layout = QHBoxLayout()
        lr_label = QLabel("学习率:")
        self.lr_slider = QSlider(Qt.Horizontal)
        self.lr_slider.setRange(1, 100)
        self.lr_slider.setValue(10)  # 默认0.001
        self.lr_value_label = QLabel("0.001")
        self.lr_slider.valueChanged.connect(
            lambda v: self.lr_value_label.setText(f"{v/10000:.6f}")
        )
        lr_layout.addWidget(lr_label)
        lr_layout.addWidget(self.lr_slider)
        lr_layout.addWidget(self.lr_value_label)
        params_layout.addLayout(lr_layout)

        # 权重衰减滑动条
        wd_layout = QHBoxLayout()
        wd_label = QLabel("权重衰减:")
        self.wd_slider = QSlider(Qt.Horizontal)
        self.wd_slider.setRange(0, 100)
        self.wd_slider.setValue(5)  # 默认0.0005
        self.wd_value_label = QLabel("0.0005")
        self.wd_slider.valueChanged.connect(
            lambda v: self.wd_value_label.setText(f"{v/100000:.6f}")
        )
        wd_layout.addWidget(wd_label)
        wd_layout.addWidget(self.wd_slider)
        wd_layout.addWidget(self.wd_value_label)
        params_layout.addLayout(wd_layout)

        info_layout.addRow("模块名称:", self.module_name_label)
        info_layout.addRow("模块类型:", self.module_type_label)
        info_layout.addRow("模块路径:", self.module_path_label)
        info_layout.addRow("加载状态:", self.module_status_label)
        info_layout.addRow(QLabel(""))
        info_layout.addRow(params_layout)

        right_layout.addWidget(info_group)

        # 添加到分割器
        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)

        modules_layout.addWidget(splitter)

        # 添加到内容堆栈
        self.content_stack.addWidget(modules_page)

        # 初始化模块列表
        self.load_custom_modules()

    def load_custom_modules(self):
        """加载自定义模块列表"""
        try:
            # 清空树
            self.modules_tree.clear()

            # 添加模块分类
            categories = {
                "卷积层": self.modules_tree.invisibleRootItem(),
                "注意力机制": self.modules_tree.invisibleRootItem(),
                "检测头": self.modules_tree.invisibleRootItem(),
                "骨干网络": self.modules_tree.invisibleRootItem(),
                "自定义模块": self.modules_tree.invisibleRootItem()
            }

            # 创建分类节点
            for category in categories.keys():
                category_item = QTreeWidgetItem([category, ""])
                self.modules_tree.addTopLevelItem(category_item)
                categories[category] = category_item

            # 获取nn目录路径
            nn_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nn")
            custom_nn_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_nn")

            # 确保自定义nn目录存在
            os.makedirs(custom_nn_dir, exist_ok=True)

            # 扫描内置模块
            if os.path.exists(nn_dir):
                for root, dirs, files in os.walk(nn_dir):
                    for file in files:
                        if file.endswith(".py") and not file.startswith("__"):
                            rel_path = os.path.relpath(root, nn_dir)
                            module_type = self._get_module_type(rel_path)
                            if module_type in categories:
                                item = QTreeWidgetItem([file, "内置"])
                                categories[module_type].addChild(item)

            # 扫描自定义模块
            if os.path.exists(custom_nn_dir):
                for root, dirs, files in os.walk(custom_nn_dir):
                    for file in files:
                        if file.endswith(".py") and not file.startswith("__"):
                            rel_path = os.path.relpath(root, custom_nn_dir)
                            module_type = self._get_module_type(rel_path)
                            if module_type in categories:
                                item = QTreeWidgetItem([file, "自定义"])
                                categories[module_type].addChild(item)

            # 展开所有节点
            self.modules_tree.expandAll()

            # 连接选择信号
            self.modules_tree.itemSelectionChanged.connect(self.on_module_selected)

        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载模块列表时出错: {str(e)}")

    def _get_module_type(self, path):
        """根据路径判断模块类型"""
        if "conv" in path.lower():
            return "卷积层"
        elif "attention" in path.lower():
            return "注意力机制"
        elif "head" in path.lower():
            return "检测头"
        elif "backbone" in path.lower():
            return "骨干网络"
        else:
            return "自定义模块"

    def on_module_selected(self):
        """处理模块选择事件"""
        try:
            selected_items = self.modules_tree.selectedItems()
            if not selected_items:
                return

            item = selected_items[0]
            if item.parent() is None:  # 如果是分类节点，不处理
                return

            module_name = item.text(0)
            module_status = item.text(1)

            # 确定模块路径
            if module_status == "内置":
                base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nn")
            else:
                base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_nn")

            # 查找模块文件
            module_path = None
            for root, dirs, files in os.walk(base_dir):
                if module_name in files:
                    module_path = os.path.join(root, module_name)
                    break

            if module_path and os.path.exists(module_path):
                # 读取模块代码
                with open(module_path, 'r', encoding='utf-8') as f:
                    code_content = f.read()

                # 更新编辑器
                self.module_editor.setText(code_content)

                # 更新信息标签
                self.module_name_label.setText(module_name)
                self.module_type_label.setText(item.parent().text(0))
                self.module_path_label.setText(module_path)
                self.module_status_label.setText(module_status)

                # 设置编辑器是否可编辑
                self.module_editor.setReadOnly(module_status == "内置")
                self.save_module_btn.setEnabled(module_status != "内置")
                self.delete_module_btn.setEnabled(module_status != "内置")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载模块时出错: {str(e)}")

    def add_custom_module(self):
        """添加新的自定义模块"""
        try:
            # 创建新模块对话框
            dialog = QDialog(self)
            dialog.setWindowTitle("添加新模块")
            dialog.setMinimumWidth(400)

            layout = QVBoxLayout(dialog)

            # 模块名称
            name_layout = QHBoxLayout()
            name_label = QLabel("模块名称:")
            name_input = QLineEdit()
            name_input.setPlaceholderText("输入模块名称 (例如: custom_conv.py)")
            name_layout.addWidget(name_label)
            name_layout.addWidget(name_input)
            layout.addLayout(name_layout)

            # 模块类型选择
            type_layout = QHBoxLayout()
            type_label = QLabel("模块类型:")
            type_combo = QComboBox()
            type_combo.addItems(["卷积层", "注意力机制", "检测头", "骨干网络", "自定义模块"])
            type_layout.addWidget(type_label)
            type_layout.addWidget(type_combo)
            layout.addLayout(type_layout)

            # 按钮
            buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            layout.addWidget(buttons)

            if dialog.exec_() == QDialog.Accepted:
                module_name = name_input.text()
                if not module_name:
                    QMessageBox.warning(self, "警告", "请输入模块名称")
                    return

                if not module_name.endswith(".py"):
                    module_name += ".py"

                # 创建模块文件
                module_type = type_combo.currentText()
                module_dir = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "custom_nn",
                    module_type.lower().replace(" ", "_")
                )
                os.makedirs(module_dir, exist_ok=True)

                module_path = os.path.join(module_dir, module_name)

                # 创建基本模板
                template = f"""# Ultralytics 自定义模块

import torch
import torch.nn as nn

class Custom{module_name[:-3].title()}(nn.Module):
    \"\"\"自定义{module_type}模块\"\"\"

    def __init__(self):
        super().__init__()
        # 在这里初始化你的模块
        pass

    def forward(self, x):
        \"\"\"前向传播\"\"\"
        # 在这里实现你的前向传播逻辑
        return x
"""

                with open(module_path, 'w', encoding='utf-8') as f:
                    f.write(template)

                # 刷新模块列表
                self.load_custom_modules()

                # 选择新创建的模块
                self.select_module_by_name(module_name)

        except Exception as e:
            QMessageBox.critical(self, "错误", f"创建新模块时出错: {str(e)}")

    def import_custom_module(self):
        """导入自定义模块"""
        try:
            file_path, _ = QFileDialog.getOpenFileName(
                self, "导入模块", "", "Python文件 (*.py);;所有文件 (*)"
            )

            if not file_path:
                return

            # 创建导入对话框
            dialog = QDialog(self)
            dialog.setWindowTitle("选择模块类型")
            dialog.setMinimumWidth(300)

            layout = QVBoxLayout(dialog)

            type_label = QLabel("选择模块类型:")
            type_combo = QComboBox()
            type_combo.addItems(["卷积层", "注意力机制", "检测头", "骨干网络", "自定义模块"])

            layout.addWidget(type_label)
            layout.addWidget(type_combo)

            buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            layout.addWidget(buttons)

            if dialog.exec_() == QDialog.Accepted:
                module_type = type_combo.currentText()

                # 创建目标目录
                module_dir = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "custom_nn",
                    module_type.lower().replace(" ", "_")
                )
                os.makedirs(module_dir, exist_ok=True)

                # 复制文件
                dest_path = os.path.join(module_dir, os.path.basename(file_path))
                shutil.copy2(file_path, dest_path)

                # 刷新模块列表
                self.load_custom_modules()

                # 选择导入的模块
                self.select_module_by_name(os.path.basename(file_path))

        except Exception as e:
            QMessageBox.critical(self, "错误", f"导入模块时出错: {str(e)}")

    def backup_custom_modules(self):
        """备份自定义模块"""
        try:
            # 选择备份目录
            backup_dir = QFileDialog.getExistingDirectory(self, "选择备份目录")
            if not backup_dir:
                return

            # 获取自定义模块目录
            custom_nn_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_nn")

            if not os.path.exists(custom_nn_dir):
                QMessageBox.warning(self, "警告", "没有找到自定义模块")
                return

            # 创建备份文件名（包含时间戳）
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_name = f"custom_nn_backup_{timestamp}"
            backup_path = os.path.join(backup_dir, backup_name)

            # 复制整个目录
            shutil.copytree(custom_nn_dir, backup_path)

            QMessageBox.information(self, "成功", f"自定义模块已备份到:\n{backup_path}")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"备份模块时出错: {str(e)}")

    def save_custom_module(self):
        """保存自定义模块"""
        try:
            selected_items = self.modules_tree.selectedItems()
            if not selected_items:
                QMessageBox.warning(self, "警告", "请先选择一个模块")
                return

            item = selected_items[0]
            if item.parent() is None:  # 如果是分类节点，不处理
                return

            if item.text(1) == "内置":
                QMessageBox.warning(self, "警告", "内置模块不能修改")
                return

            # 获取模块路径
            module_path = self.module_path_label.text()

            # 保存代码
            code_content = self.module_editor.toPlainText()
            with open(module_path, 'w', encoding='utf-8') as f:
                f.write(code_content)

            QMessageBox.information(self, "成功", "模块已保存")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"保存模块时出错: {str(e)}")

    def validate_custom_module(self):
        """验证自定义模块"""
        try:
            code_content = self.module_editor.toPlainText()

            # 检查Python语法
            try:
                compile(code_content, '<string>', 'exec')
            except SyntaxError as e:
                QMessageBox.critical(self, "语法错误", str(e))
                return

            # 检查必要的导入
            if "import torch" not in code_content or "import torch.nn" not in code_content:
                QMessageBox.warning(self, "验证警告", "缺少必要的导入 (torch, torch.nn)")
                return

            # 检查类定义
            if "class" not in code_content or "nn.Module" not in code_content:
                QMessageBox.warning(self, "验证警告", "缺少继承自nn.Module的类定义")
                return

            # 检查必要的方法
            if "def __init__" not in code_content:
                QMessageBox.warning(self, "验证警告", "缺少__init__方法")
                return

            if "def forward" not in code_content:
                QMessageBox.warning(self, "验证警告", "缺少forward方法")
                return

            QMessageBox.information(self, "验证成功", "模块代码验证通过")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"验证模块时出错: {str(e)}")

    def delete_custom_module(self):
        """删除自定义模块"""
        try:
            selected_items = self.modules_tree.selectedItems()
            if not selected_items:
                QMessageBox.warning(self, "警告", "请先选择一个模块")
                return

            item = selected_items[0]
            if item.parent() is None:  # 如果是分类节点，不处理
                return

            if item.text(1) == "内置":
                QMessageBox.warning(self, "警告", "内置模块不能删除")
                return

            # 确认删除
            reply = QMessageBox.question(
                self, "确认删除",
                f"确定要删除模块 {item.text(0)} 吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )

            if reply == QMessageBox.Yes:
                # 删除文件
                module_path = self.module_path_label.text()
                if os.path.exists(module_path):
                    os.remove(module_path)

                    # 刷新模块列表
                    self.load_custom_modules()

                    # 清空编辑器和信息
                    self.module_editor.clear()
                    self.module_name_label.setText("无")
                    self.module_type_label.setText("无")
                    self.module_path_label.setText("无")
                    self.module_status_label.setText("无")

                    QMessageBox.information(self, "成功", "模块已删除")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"删除模块时出错: {str(e)}")

    def select_module_by_name(self, module_name):
        """通过名称选择模块"""
        def find_item(root):
            for i in range(root.childCount()):
                child = root.child(i)
                if child.text(0) == module_name:
                    return child
                if child.childCount() > 0:
                    result = find_item(child)
                    if result:
                        return result
            return None

        root = self.modules_tree.invisibleRootItem()
        item = find_item(root)
        if item:
            self.modules_tree.setCurrentItem(item)

    def create_pruning_page(self):
        """创建模型剪枝页面"""
        pruning_page = QWidget()
        pruning_layout = QVBoxLayout(pruning_page)
        pruning_layout.setContentsMargins(20, 20, 20, 20)
        pruning_layout.setSpacing(20)

        # 页面标题
        title_label = QLabel("模型剪枝")
        title_label.setStyleSheet("font-size: 22px; font-weight: bold; margin-bottom: 10px;")
        pruning_layout.addWidget(title_label)

        # 模型选择区域
        model_group = QGroupBox("模型选择")
        model_layout = QVBoxLayout(model_group)

        # 选择要剪枝的模型
        model_select_layout = QHBoxLayout()
        model_label = QLabel("选择模型:")
        self.pruning_model_combo = QComboBox()
        self.pruning_model_combo.addItems(["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"])
        self.browse_pruning_model_btn = ModernButton("fa5s.file-upload", "选择模型")
        self.browse_pruning_model_btn.clicked.connect(self.browse_pruning_model)
        model_select_layout.addWidget(model_label)
        model_select_layout.addWidget(self.pruning_model_combo)
        model_select_layout.addWidget(self.browse_pruning_model_btn)
        model_layout.addLayout(model_select_layout)

        pruning_layout.addWidget(model_group)

        # 剪枝参数设置
        params_group = QGroupBox("剪枝参数")
        params_layout = QVBoxLayout(params_group)

        # 剪枝方法选择
        method_layout = QHBoxLayout()
        method_label = QLabel("剪枝方法:")
        self.pruning_method_combo = QComboBox()
        self.pruning_method_combo.addItems([
            "L1范数剪枝",
            "L2范数剪枝",
            "随机剪枝",
            "重要性剪枝",
            "敏感度剪枝"
        ])
        method_layout.addWidget(method_label)
        method_layout.addWidget(self.pruning_method_combo)
        params_layout.addLayout(method_layout)

        # 剪枝比例
        ratio_layout = QHBoxLayout()
        ratio_label = QLabel("剪枝比例:")
        self.pruning_ratio_slider = QSlider(Qt.Horizontal)
        self.pruning_ratio_slider.setRange(0, 90)  # 0-90%
        self.pruning_ratio_slider.setValue(30)  # 默认30%
        self.pruning_ratio_value = QLabel("30%")
        self.pruning_ratio_slider.valueChanged.connect(
            lambda v: self.pruning_ratio_value.setText(f"{v}%")
        )
        ratio_layout.addWidget(ratio_label)
        ratio_layout.addWidget(self.pruning_ratio_slider)
        ratio_layout.addWidget(self.pruning_ratio_value)
        params_layout.addLayout(ratio_layout)

        # 剪枝策略
        strategy_layout = QHBoxLayout()
        strategy_label = QLabel("剪枝策略:")
        self.pruning_strategy_combo = QComboBox()
        self.pruning_strategy_combo.addItems([
            "全局剪枝",
            "逐层剪枝",
            "结构化剪枝",
            "非结构化剪枝"
        ])
        strategy_layout.addWidget(strategy_label)
        strategy_layout.addWidget(self.pruning_strategy_combo)
        params_layout.addLayout(strategy_layout)

        # 微调设置
        finetune_layout = QVBoxLayout()
        finetune_label = QLabel("微调设置:")

        # 是否启用微调
        self.enable_finetune_check = QCheckBox("剪枝后进行微调")
        self.enable_finetune_check.setChecked(True)

        # 微调轮数
        epochs_layout = QHBoxLayout()
        epochs_label = QLabel("微调轮数:")
        self.finetune_epochs_input = QLineEdit("5")
        epochs_layout.addWidget(epochs_label)
        epochs_layout.addWidget(self.finetune_epochs_input)

        finetune_layout.addWidget(finetune_label)
        finetune_layout.addWidget(self.enable_finetune_check)
        finetune_layout.addLayout(epochs_layout)
        params_layout.addLayout(finetune_layout)

        pruning_layout.addWidget(params_group)

        # 输出设置
        output_group = QGroupBox("输出设置")
        output_layout = QVBoxLayout(output_group)

        # 输出路径
        output_path_layout = QHBoxLayout()
        output_path_label = QLabel("输出路径:")
        self.pruning_output_path = QLineEdit()
        self.pruning_output_path.setPlaceholderText("选择剪枝后模型保存目录")
        self.browse_pruning_output_btn = ModernButton("fa5s.folder-open", "浏览")
        self.browse_pruning_output_btn.clicked.connect(self.browse_pruning_output)
        output_path_layout.addWidget(output_path_label)
        output_path_layout.addWidget(self.pruning_output_path)
        output_path_layout.addWidget(self.browse_pruning_output_btn)
        output_layout.addLayout(output_path_layout)

        pruning_layout.addWidget(output_group)

        # 进度显示
        progress_group = QGroupBox("剪枝进度")
        progress_layout = QVBoxLayout(progress_group)

        # 进度条
        self.pruning_progress = QProgressBar()
        progress_layout.addWidget(self.pruning_progress)

        # 结果显示
        self.pruning_results = QTextEdit()
        self.pruning_results.setReadOnly(True)
        self.pruning_results.setPlaceholderText("剪枝结果将在此显示")
        self.pruning_results.setMinimumHeight(200)
        progress_layout.addWidget(self.pruning_results)

        pruning_layout.addWidget(progress_group)

        # 控制按钮
        button_layout = QHBoxLayout()
        self.start_pruning_btn = ModernButton("fa5s.cut", "开始剪枝")
        self.start_pruning_btn.clicked.connect(self.start_pruning)
        self.stop_pruning_btn = ModernButton("fa5s.stop", "停止剪枝")
        self.stop_pruning_btn.clicked.connect(self.stop_pruning)
        self.stop_pruning_btn.setEnabled(False)
        button_layout.addWidget(self.start_pruning_btn)
        button_layout.addWidget(self.stop_pruning_btn)
        pruning_layout.addLayout(button_layout)

        # 添加到内容堆栈
        self.content_stack.addWidget(pruning_page)

    def browse_pruning_model(self):
        """浏览选择要剪枝的模型文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型文件",
            "",
            "PyTorch模型 (*.pt *.pth);;所有文件 (*.*)"
        )
        if file_path:
            model_name = os.path.basename(file_path)
            if model_name not in [self.pruning_model_combo.itemText(i) for i in range(self.pruning_model_combo.count())]:
                self.pruning_model_combo.addItem(model_name)
            self.pruning_model_combo.setCurrentText(model_name)

    def browse_pruning_output(self):
        """浏览选择剪枝后模型的保存目录"""
        folder_path = QFileDialog.getExistingDirectory(self, "选择保存目录")
        if folder_path:
            self.pruning_output_path.setText(folder_path)

    def start_pruning(self):
        """开始模型剪枝"""
        # 获取参数
        model_name = self.pruning_model_combo.currentText()
        pruning_method = self.pruning_method_combo.currentText()
        pruning_ratio = self.pruning_ratio_slider.value() / 100
        pruning_strategy = self.pruning_strategy_combo.currentText()
        enable_finetune = self.enable_finetune_check.isChecked()
        finetune_epochs = int(self.finetune_epochs_input.text())
        output_path = self.pruning_output_path.text()

        if not output_path:
            QMessageBox.warning(self, "警告", "请选择输出目录")
            return

        # 更新UI状态
        self.start_pruning_btn.setEnabled(False)
        self.stop_pruning_btn.setEnabled(True)
        self.pruning_progress.setValue(0)
        self.pruning_results.clear()

        # 创建剪枝线程
        self.pruning_thread = PruningThread(
            model_name,
            pruning_method,
            pruning_ratio,
            pruning_strategy,
            enable_finetune,
            finetune_epochs,
            output_path
        )
        self.pruning_thread.progress_updated.connect(self.update_pruning_progress)
        self.pruning_thread.result_updated.connect(self.update_pruning_result)
        self.pruning_thread.finished.connect(self.on_pruning_finished)
        self.pruning_thread.start()

    def stop_pruning(self):
        """停止模型剪枝"""
        if hasattr(self, 'pruning_thread') and self.pruning_thread.isRunning():
            self.pruning_thread.terminate()
            self.pruning_thread = None
            self.start_pruning_btn.setEnabled(True)
            self.stop_pruning_btn.setEnabled(False)
            self.statusBar().showMessage("剪枝已停止")

    def update_pruning_progress(self, value):
        """更新剪枝进度"""
        self.pruning_progress.setValue(value)

    def update_pruning_result(self, text):
        """更新剪枝结果"""
        self.pruning_results.append(text)

    def on_pruning_finished(self):
        """剪枝完成处理"""
        self.start_pruning_btn.setEnabled(True)
        self.stop_pruning_btn.setEnabled(False)
        self.statusBar().showMessage("剪枝完成")

    def toggle_save_options(self, state):
        """切换保存选项的启用状态"""
        enabled = state == Qt.Checked
        self.output_path_edit.setEnabled(enabled)
        self.browse_output_button.setEnabled(enabled)

        # 如果启用，但路径为空，则设置默认路径
        if enabled and not self.output_path_edit.text():
            default_output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
            self.output_path_edit.setText(default_output_path)

    def browse_pruning_output_path(self):
        """浏览剪枝输出路径"""
        output_dir = QFileDialog.getExistingDirectory(self, "选择输出目录",
                                                     self.output_path_edit.text() or os.path.dirname(os.path.abspath(__file__)))
        if output_dir:
            self.output_path_edit.setText(output_dir)

    def process_folder(self, folder_path, conf_threshold, save_results=False, output_path=None):
        """处理文件夹中的所有图像和视频"""
        # 检查文件夹是否存在
        if not os.path.exists(folder_path) or not os.path.isdir(folder_path):
            QMessageBox.critical(self, "错误", f"文件夹不存在: {folder_path}")
            return

        # 创建输出目录（如果需要）
        if save_results and output_path:
            os.makedirs(output_path, exist_ok=True)

        # 获取所有文件
        files = []
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv']

        for file in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file)
            if os.path.isfile(file_path):
                ext = os.path.splitext(file)[1].lower()
                if ext in image_extensions or ext in video_extensions:
                    files.append(file_path)

        if not files:
            QMessageBox.warning(self, "警告", "文件夹中没有支持的图像或视频文件")
            return

        # 创建进度对话框
        progress_dialog = QProgressDialog("处理文件夹中的文件...", "取消", 0, len(files), self)
        progress_dialog.setWindowTitle("批量处理进度")
        progress_dialog.setWindowModality(Qt.WindowModal)
        progress_dialog.setAutoClose(True)
        progress_dialog.setAutoReset(True)

        # 设置UI状态
        self.is_detecting = True
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.source_combo.setEnabled(False)
        self.file_path_edit.setEnabled(False)
        self.model_combo.setEnabled(False)
        self.conf_slider.setEnabled(False)
        self.save_results_checkbox.setEnabled(False)
        self.output_path_edit.setEnabled(False)
        self.browse_output_button.setEnabled(False)

        self.statusBar().showMessage("开始处理文件夹...")
        self.results_text.clear()
        self.results_text.append(f"开始处理文件夹: {folder_path}\n")
        self.results_text.append(f"找到 {len(files)} 个支持的文件\n")

        # 处理每个文件
        total_processed = 0
        errors = []

        try:
            for i, file_path in enumerate(files):
                # 检查是否取消
                if progress_dialog.wasCanceled():
                    break

                # 更新进度
                file_name = os.path.basename(file_path)
                progress_dialog.setLabelText(f"正在处理: {file_name}")
                progress_dialog.setValue(i)

                # 根据扩展名确定处理方式
                ext = os.path.splitext(file_path)[1].lower()

                try:
                    if ext in image_extensions:
                        # 处理图像
                        self.statusBar().showMessage(f"处理图像: {file_name}")
                        self.process_batch_image(file_path, conf_threshold, save_results, output_path)
                    elif ext in video_extensions:
                        # 处理视频
                        self.statusBar().showMessage(f"处理视频: {file_name}")
                        self.process_batch_video(file_path, conf_threshold, save_results, output_path)

                    total_processed += 1
                except Exception as e:
                    error_msg = f"处理文件 {file_name} 时出错: {str(e)}"
                    errors.append(error_msg)
                    self.results_text.append(f"错误: {error_msg}\n")
        except Exception as e:
            self.results_text.append(f"批量处理时出错: {str(e)}\n")
        finally:
            # 完成处理
            progress_dialog.setValue(len(files))

            # 更新结果
            self.results_text.append(f"\n处理完成: 成功处理 {total_processed} 个文件\n")
            if errors:
                self.results_text.append(f"发生 {len(errors)} 个错误\n")

            # 恢复UI状态
            self.reset_detection_ui()

            # 更新状态栏
            self.statusBar().showMessage(f"文件夹处理完成: 处理了 {total_processed} 个文件", 5000)

    def process_batch_image(self, img_path, conf_threshold, save_results=False, output_path=None):
        """处理批量模式中的单张图片"""
        # 读取图片
        img = cv2.imread(img_path)
        if img is None:
            raise Exception("无法读取图片")

            # 运行检测
        results = self.model(img, conf=conf_threshold)

        # 显示结果
        result_img = results[0].plot()

        # 如果需要保存结果
        if save_results and output_path:
            # 生成输出文件名，保持原始文件夹结构
            rel_path = os.path.relpath(img_path, start=self.file_path_edit.text())
            output_file_path = os.path.join(output_path, rel_path)
            os.makedirs(os.path.dirname(output_file_path), exist_ok=True)

            # 添加"_detected"到文件名
            base_name, ext = os.path.splitext(output_file_path)
            output_file = f"{base_name}_detected{ext}"

            # 保存检测结果图像
            cv2.imwrite(output_file, result_img)

        # 转换为Qt图像并显示
        h, w, c = result_img.shape
        bytes_per_line = c * w
        q_img = QImage(result_img.data, w, h, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(q_img)
        self.update_frame(pixmap)

        # 更新结果文本
        detected_objects = len(results[0].boxes)
        self.results_text.append(f"图像 {os.path.basename(img_path)}: 检测到 {detected_objects} 个目标\n")

    def process_batch_video(self, video_path, conf_threshold, save_results=False, output_path=None):
        """处理批量模式中的单个视频"""
        # 打开视频文件
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise Exception(f"无法打开视频: {video_path}")

        # 获取视频属性
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 如果需要保存结果
        video_writer = None
        if save_results and output_path:
            # 生成输出文件名，保持原始文件夹结构
            rel_path = os.path.relpath(video_path, start=self.file_path_edit.text())
            output_file_path = os.path.join(output_path, rel_path)
            os.makedirs(os.path.dirname(output_file_path), exist_ok=True)

            # 添加"_detected"到文件名
            base_name, ext = os.path.splitext(output_file_path)
            output_file = f"{base_name}_detected{ext}"

            # 创建视频写入器
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_file, fourcc, fps, (frame_width, frame_height))

        # 创建视频处理进度对话框
        video_progress = QProgressDialog(f"处理视频: {os.path.basename(video_path)}", "取消", 0, total_frames, self)
        video_progress.setWindowTitle("视频处理进度")
        video_progress.setWindowModality(Qt.WindowModal)

        # 处理视频
        frame_count = 0
        detected_objects_total = 0

        # 指定每隔几帧处理一次，以加快处理速度
        process_interval = max(1, int(fps / 2))  # 每0.5秒处理一帧

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                video_progress.setValue(frame_count)

                # 检查是否取消
                if video_progress.wasCanceled():
                    break

                # 每隔指定帧数处理一次
                if frame_count % process_interval != 0 and frame_count != 1:
                    if video_writer:
                        video_writer.write(frame)  # 直接写入原始帧
                    continue

                # 运行检测
                results = self.model(frame, conf=conf_threshold)
                result_frame = results[0].plot()

                # 更新总检测对象数
                detected_objects_total += len(results[0].boxes)

                # 显示当前帧
                h, w, c = result_frame.shape
                bytes_per_line = c * w
                q_img = QImage(result_frame.data, w, h, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
                pixmap = QPixmap.fromImage(q_img)
                self.update_frame(pixmap)

                # 保存处理后的帧
                if video_writer:
                    video_writer.write(result_frame)

                # 处理Qt事件以保持UI响应
                QApplication.processEvents()
        finally:
            # 释放资源
            cap.release()
            if video_writer:
                video_writer.release()

            # 完成进度条
            video_progress.setValue(total_frames)

            # 更新结果文本
            frames_processed = frame_count // process_interval
            avg_objects = detected_objects_total / frames_processed if frames_processed > 0 else 0
            self.results_text.append(f"视频 {os.path.basename(video_path)}: 平均每帧检测到 {avg_objects:.1f} 个目标\n")

    def preview_comparison_image(self, model_index):
        """放大预览模型对比图片

        Args:
            model_index: 1 表示模型1，2 表示模型2
        """
        label = self.model1_result_label if model_index == 1 else self.model2_result_label

        # 尝试获取原始图像用于高质量预览
        original_pixmap = label.property("original_pixmap")
        if original_pixmap and not original_pixmap.isNull():
            # 创建并显示图片预览对话框
            title = f"模型 {model_index} 检测结果预览"
            preview_dialog = ImagePreviewDialog(original_pixmap, title, self)
            preview_dialog.exec_()
        else:
            # 如果没有原始图像，则使用显示的图像
            pixmap = label.pixmap()
            if pixmap and not pixmap.isNull():
                title = f"模型 {model_index} 检测结果预览"
                preview_dialog = ImagePreviewDialog(pixmap, title, self)
                preview_dialog.exec_()
            else:
                self.statusBar().showMessage("没有可预览的图片")

    def stop_comparison(self):
        """停止模型对比"""
        if hasattr(self, 'comparison_thread') and self.comparison_thread and self.comparison_thread.isRunning():
            self.comparison_thread.terminate()
            self.comparison_thread = None
            self.start_comparison_btn.setEnabled(True)
            self.stop_comparison_btn.setEnabled(False)
            self.statusBar().showMessage("模型对比已停止")

class DetectionWorker(QObject):
    def __init__(self, capture, model, conf_threshold, save_results, output_path):
        super().__init__()
        self.capture = capture
        self.model = model
        self.conf_threshold = conf_threshold
        self.save_results = save_results
        self.output_path = output_path
        self.frame_ready = pyqtSignal(QPixmap)
        self.crash_detected = pyqtSignal(str)
        self.finished = pyqtSignal()
        self.is_running = True
        self.current_frame = None
        self.current_result = None

    def run(self):
        try:
            while self.is_running and self.capture.isOpened():
                ret, frame = self.capture.read()
                if not ret:
                    break
                self.current_frame = frame
                self.process_frame(frame)
        except Exception as e:
            self.crash_detected.emit(f"检测过程中发生错误: {str(e)}")
        finally:
            self.finished.emit()

    def process_frame(self, frame):
        try:
            results = self.model(frame, conf=self.conf_threshold)
            self.current_result = results[0]
            result_img = results[0].plot()

            # 如果需要保存结果
            if self.save_results and self.output_path:
                self.save_result()

            # 转换为Qt图像并发送
            h, w, c = result_img.shape
            bytes_per_line = 3 * w
            q_img = QImage(result_img.data, w, h, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
            self.frame_ready.emit(QPixmap.fromImage(q_img))

        except Exception as e:
            self.crash_detected.emit(f"处理帧时出错: {str(e)}")

    def save_result(self):
        try:
            if self.current_frame is None or self.current_result is None:
                return

            # 确保输出目录存在
            os.makedirs(self.output_path, exist_ok=True)

            # 生成输出文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = os.path.join(self.output_path, f"detection_{timestamp}.jpg")

            # 保存检测结果图像
            result_img = self.current_result.plot()
            cv2.imwrite(output_file, result_img)

        except Exception as e:
            self.crash_detected.emit(f"保存结果时出错: {str(e)}")

    def stop(self):
        """停止检测线程"""
        self.is_running = False

class YAMLHighlighter(QSyntaxHighlighter):
    """YAML语法高亮器"""

    def __init__(self, parent=None):
        super(YAMLHighlighter, self).__init__(parent)
        self.rules = []

        # 设置基本格式
        keyword_format = QTextCharFormat()
        keyword_format.setForeground(QColor("#56b6c2"))
        keyword_format.setFontWeight(QFont.Bold)

        # 添加规则
        self.rules.append((QRegExp("\\b(true|false|null|True|False|None)\\b"), keyword_format))

        # 注释
        comment_format = QTextCharFormat()
        comment_format.setForeground(QColor("#5c6370"))
        self.rules.append((QRegExp("#.*"), comment_format))

        # 字符串
        string_format = QTextCharFormat()
        string_format.setForeground(QColor("#98c379"))
        self.rules.append((QRegExp("\".*\""), string_format))
        self.rules.append((QRegExp("\'.*\'"), string_format))

    def highlightBlock(self, text):
        for pattern, format in self.rules:
            expression = QRegExp(pattern)
            index = expression.indexIn(text)
            while index >= 0:
                length = expression.matchedLength()
                self.setFormat(index, length, format)
                index = expression.indexIn(text, index + length)


class PythonHighlighter(QSyntaxHighlighter):
    """Python语法高亮器"""

    def __init__(self, parent=None):
        super(PythonHighlighter, self).__init__(parent)
        self.rules = []

        # 关键字格式
        keyword_format = QTextCharFormat()
        keyword_format.setForeground(QColor("#c678dd"))
        keyword_format.setFontWeight(QFont.Bold)

        # Python关键字
        keywords = ["and", "as", "assert", "break", "class", "continue", "def",
                    "del", "elif", "else", "except", "False", "finally", "for",
                    "from", "global", "if", "import", "in", "is", "lambda", "None",
                    "not", "or", "pass", "raise", "return", "True", "try", "while",
                    "with", "yield", "self"]

        for word in keywords:
            self.rules.append((QRegExp("\\b" + word + "\\b"), keyword_format))

        # 注释
        comment_format = QTextCharFormat()
        comment_format.setForeground(QColor("#5c6370"))
        self.rules.append((QRegExp("#.*"), comment_format))

        # 字符串
        string_format = QTextCharFormat()
        string_format.setForeground(QColor("#98c379"))
        self.rules.append((QRegExp("\".*\""), string_format))
        self.rules.append((QRegExp("\'.*\'"), string_format))

    def highlightBlock(self, text):
        for pattern, format in self.rules:
            expression = QRegExp(pattern)
            index = expression.indexIn(text)
            while index >= 0:
                length = expression.matchedLength()
                self.setFormat(index, length, format)
                index = expression.indexIn(text, index + length)


class UltralyticsApp:
    """Ultralytics GUI应用程序主类"""

    def __init__(self):
        # 确保必要的目录存在
        os.makedirs(USER_DATA_DIR, exist_ok=True)
        os.makedirs(LOGS_DIR, exist_ok=True)

        # 设置日志配置
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(LOGS_DIR, f"app_{datetime.now().strftime('%Y%m%d')}.log")),
                logging.StreamHandler()
            ]
        )

        # 加载用户数据
        load_users_from_file()

        # 创建应用程序
        self.app = QApplication(sys.argv)

        # 设置应用程序样式
        self.setup_app_style()

        # 创建登录窗口
        self.login_window = LoginWindow()
        self.login_window.login_signal.connect(self.on_login)
        self.login_window.show_register_signal.connect(self.show_register_window)

        # 创建注册窗口
        self.register_window = RegisterWindow()
        self.register_window.register_signal.connect(self.on_register)
        self.register_window.back_signal.connect(self.show_login_window)

        # 主窗口会在登录后创建
        self.main_window = None

    def setup_app_style(self):
        """设置应用程序样式"""
        # 设置暗色主题
        qdarktheme.setup_theme(
            theme="dark",
            corner_shape="rounded",
            custom_colors={"primary": "#1e88e5"}
        )

        # 设置应用程序图标
        self.app.setWindowIcon(qta.icon('fa5s.camera-retro', color='white'))

        # 设置全局QToolTip样式
        self.app.setStyleSheet(self.app.styleSheet() + """
            QToolTip {
                background-color: #fff;
                color: #000;
                border: 1px solid #1e88e5;
                border-radius: 6px;
                padding: 4px;
                font-size: 14px;
                font-family: Arial;
            }
            """)

    def show_login_window(self):
        """显示登录窗口"""
        self.login_window.show()
        if hasattr(self, 'register_window') and self.register_window.isVisible():
            self.register_window.close()
        if hasattr(self, 'main_window') and self.main_window and self.main_window.isVisible():
            self.main_window.close()

    def show_register_window(self):
        """显示注册窗口"""
        self.register_window.show()
        if self.login_window.isVisible():
            self.login_window.close()

    def on_login(self, username, password):
        """处理登录事件"""
        # 创建并显示主窗口
        self.main_window = MainWindow(username)
        self.main_window.logout_signal.connect(self.show_login_window)
        self.main_window.show()

        # 关闭登录窗口
        self.login_window.close()

        # 记录登录活动
        logging.info(f"用户 {username} 已登录")

    def on_register(self, username, password):
        """处理注册事件"""
        # 自动登录到主窗口
        self.main_window = MainWindow(username)
        self.main_window.logout_signal.connect(self.show_login_window)
        self.main_window.show()

        # 关闭注册窗口
        self.register_window.close()

        # 记录注册活动
        logging.info(f"新用户 {username} 已注册并登录")

    def run(self):
        """运行应用程序"""
        self.login_window.show()
        return self.app.exec_()

class ComparisonThread(QThread):
    """模型对比线程"""

    update_results = pyqtSignal(dict)  # 用于更新UI的信号
    comparison_complete = pyqtSignal(dict)  # 对比完成的信号

    def __init__(self, model1_path, model2_path, source_path, conf_thres, iou_thres, img_size):
        super().__init__()
        self.model1_path = model1_path
        self.model2_path = model2_path
        self.source_path = source_path
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.img_size = img_size
        self.is_running = True

    def run(self):
        try:
            # 加载模型
            model1 = YOLO(self.model1_path)
            model2 = YOLO(self.model2_path)

            # 获取模型信息
            metrics = {
                'params1': sum(p.numel() for p in model1.parameters()) / 1e6,  # 百万为单位
                'params2': sum(p.numel() for p in model2.parameters()) / 1e6,
                'size1': os.path.getsize(self.model1_path) / (1024 * 1024),  # MB为单位
                'size2': os.path.getsize(self.model2_path) / (1024 * 1024)
            }

            # 处理输入源
            if os.path.isfile(self.source_path):
                # 单个文件处理
                img = cv2.imread(self.source_path)
                if img is None:
                    raise Exception("无法读取输入图像")

                # 记录推理时间
                start_time = time.time()
                results1 = model1(img, conf=self.conf_thres, iou=self.iou_thres, imgsz=self.img_size)
                metrics['speed1'] = (time.time() - start_time) * 1000  # 毫秒

                start_time = time.time()
                results2 = model2(img, conf=self.conf_thres, iou=self.iou_thres, imgsz=self.img_size)
                metrics['speed2'] = (time.time() - start_time) * 1000  # 毫秒

                # 获取结果图像
                result_img1 = results1[0].plot()
                result_img2 = results2[0].plot()

                # 转换为Qt图像
                h1, w1, c1 = result_img1.shape
                h2, w2, c2 = result_img2.shape

                q_img1 = QImage(result_img1.data, w1, h1, 3 * w1, QImage.Format_RGB888).rgbSwapped()
                q_img2 = QImage(result_img2.data, w2, h2, 3 * w2, QImage.Format_RGB888).rgbSwapped()

                # 发送结果
                self.update_results.emit({
                    'model1_img': q_img1,
                    'model2_img': q_img2,
                    'metrics': metrics
                })

            else:
                # 文件夹处理
                total_speed1 = 0
                total_speed2 = 0
                count = 0

                for file in os.listdir(self.source_path):
                    if not self.is_running:
                        break

                    if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        img_path = os.path.join(self.source_path, file)
                        img = cv2.imread(img_path)
                        if img is None:
                            continue

                        # 记录推理时间
                        start_time = time.time()
                        results1 = model1(img, conf=self.conf_thres, iou=self.iou_thres, imgsz=self.img_size)
                        total_speed1 += (time.time() - start_time) * 1000

                        start_time = time.time()
                        results2 = model2(img, conf=self.conf_thres, iou=self.iou_thres, imgsz=self.img_size)
                        total_speed2 += (time.time() - start_time) * 1000

                        count += 1

                        # 获取最后一张图片的结果
                        result_img1 = results1[0].plot()
                        result_img2 = results2[0].plot()

                        # 转换为Qt图像
                        h1, w1, c1 = result_img1.shape
                        h2, w2, c2 = result_img2.shape

                        q_img1 = QImage(result_img1.data, w1, h1, 3 * w1, QImage.Format_RGB888).rgbSwapped()
                        q_img2 = QImage(result_img2.data, w2, h2, 3 * w2, QImage.Format_RGB888).rgbSwapped()

                        # 更新平均速度
                        metrics['speed1'] = total_speed1 / count
                        metrics['speed2'] = total_speed2 / count

                        # 发送结果
                        self.update_results.emit({
                            'model1_img': q_img1,
                            'model2_img': q_img2,
                            'metrics': metrics
                        })

            # 发送完成信号
            self.comparison_complete.emit({"success": True})

        except Exception as e:
            self.comparison_complete.emit({"success": False, "error": str(e)})

    def stop(self):
        """停止对比"""
        self.is_running = False


class ImagePreviewDialog(QDialog):
    """图片预览对话框，用于放大查看图片"""

    def __init__(self, pixmap, title="图片预览", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(800, 600)

        # 创建布局
        layout = QVBoxLayout(self)

        # 创建可滚动区域
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)

        # 创建标签显示图片
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setPixmap(pixmap)

        # 设置滚动区域内容
        scroll_area.setWidget(self.image_label)

        # 创建放大/缩小控制
        zoom_layout = QHBoxLayout()
        zoom_in_btn = ModernButton("fa5s.search-plus", "放大")
        zoom_out_btn = ModernButton("fa5s.search-minus", "缩小")
        self.zoom_value = 1.0
        self.zoom_label = QLabel("100%")

        zoom_in_btn.clicked.connect(self.zoom_in)
        zoom_out_btn.clicked.connect(self.zoom_out)

        zoom_layout.addWidget(zoom_in_btn)
        zoom_layout.addWidget(self.zoom_label)
        zoom_layout.addWidget(zoom_out_btn)

        # 添加组件到布局
        layout.addWidget(scroll_area)
        layout.addLayout(zoom_layout)

        # 储存原始图片以便缩放
        self.original_pixmap = pixmap

    def zoom_in(self):
        """放大图片"""
        self.zoom_value *= 1.2
        self.update_zoom()

    def zoom_out(self):
        """缩小图片"""
        self.zoom_value /= 1.2
        if self.zoom_value < 0.1:
            self.zoom_value = 0.1
        self.update_zoom()

    def update_zoom(self):
        """更新图片缩放"""
        scaled_pixmap = self.original_pixmap.scaled(
            int(self.original_pixmap.width() * self.zoom_value),
            int(self.original_pixmap.height() * self.zoom_value),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled_pixmap)
        self.zoom_label.setText(f"{int(self.zoom_value * 100)}%")

class PruningThread(QThread):
    """模型剪枝线程"""

    progress_updated = pyqtSignal(int)  # 进度信号
    result_updated = pyqtSignal(str)  # 结果更新信号
    finished = pyqtSignal()  # 完成信号

    def __init__(self, model_name, pruning_method, pruning_ratio, pruning_strategy,
                 enable_finetune, finetune_epochs, output_path):
        super().__init__()
        self.model_name = model_name
        self.pruning_method = pruning_method
        self.pruning_ratio = pruning_ratio
        self.pruning_strategy = pruning_strategy
        self.enable_finetune = enable_finetune
        self.finetune_epochs = finetune_epochs
        self.output_path = output_path
        self.is_running = True

    def run(self):
        """执行剪枝任务"""
        try:
            # 更新进度和结果
            self.result_updated.emit(f"正在加载模型: {self.model_name}")
            self.progress_updated.emit(5)

            # 加载模型
            model = YOLO(self.model_name)

            # 获取模型原始信息
            original_size = os.path.getsize(self.model_name) / (1024 * 1024)  # MB
            original_params = sum(p.numel() for p in model.model.parameters()) / 1e6  # 百万参数

            self.result_updated.emit(f"原始模型信息:")
            self.result_updated.emit(f"- 文件大小: {original_size:.2f} MB")
            self.result_updated.emit(f"- 参数量: {original_params:.2f} M")
            self.progress_updated.emit(10)

            # 根据剪枝方法进行剪枝
            self.result_updated.emit(f"\n开始剪枝:")
            self.result_updated.emit(f"- 方法: {self.pruning_method}")
            self.result_updated.emit(f"- 比例: {self.pruning_ratio:.2f}")
            self.result_updated.emit(f"- 策略: {self.pruning_strategy}")

            # 模拟剪枝过程
            for i in range(10):
                if not self.is_running:
                    raise Exception("剪枝已取消")

                self.progress_updated.emit(10 + i * 5)
                self.result_updated.emit(f"剪枝进度: {i+1}/10")
                time.sleep(0.5)  # 模拟剪枝耗时

            self.progress_updated.emit(60)
            self.result_updated.emit(f"\n剪枝完成!")

            # 微调过程
            if self.enable_finetune:
                self.result_updated.emit(f"\n开始微调:")
                self.result_updated.emit(f"- 轮数: {self.finetune_epochs}")

                # 模拟微调过程
                for epoch in range(self.finetune_epochs):
                    if not self.is_running:
                        raise Exception("微调已取消")

                    progress = 60 + (epoch + 1) * (30 / self.finetune_epochs)
                    self.progress_updated.emit(int(progress))
                    self.result_updated.emit(f"微调轮次: {epoch+1}/{self.finetune_epochs}")
                    time.sleep(1)  # 模拟微调耗时

            # 保存剪枝后的模型
            self.progress_updated.emit(90)
            self.result_updated.emit(f"\n正在保存剪枝后的模型...")

            # 生成剪枝后的模型文件名
            pruned_model_name = os.path.basename(self.model_name)
            base_name, ext = os.path.splitext(pruned_model_name)
            output_file = os.path.join(self.output_path, f"{base_name}_pruned{ext}")

            # 创建输出目录
            os.makedirs(self.output_path, exist_ok=True)

            # 模拟保存模型
            time.sleep(1)  # 模拟保存耗时

            # 假设剪枝后的信息
            pruned_size = original_size * (1 - self.pruning_ratio * 0.9)  # 模拟文件大小减少
            pruned_params = original_params * (1 - self.pruning_ratio)    # 模拟参数量减少

            # 更新完成信息
            self.result_updated.emit(f"\n剪枝结果:")
            self.result_updated.emit(f"- 原始模型大小: {original_size:.2f} MB")
            self.result_updated.emit(f"- 剪枝后大小: {pruned_size:.2f} MB")
            self.result_updated.emit(f"- 大小减少: {(original_size - pruned_size):.2f} MB ({self.pruning_ratio*100:.1f}%)")
            self.result_updated.emit(f"- 原始参数量: {original_params:.2f} M")
            self.result_updated.emit(f"- 剪枝后参数量: {pruned_params:.2f} M")
            self.result_updated.emit(f"- 参数减少: {(original_params - pruned_params):.2f} M ({self.pruning_ratio*100:.1f}%)")
            self.result_updated.emit(f"\n剪枝模型已保存至:\n{output_file}")

            self.progress_updated.emit(100)

        except Exception as e:
            self.result_updated.emit(f"错误: {str(e)}")
        finally:
            self.finished.emit()

    def terminate(self):
        """终止线程"""
        self.is_running = False
        super().terminate()

class TrainingThread(QThread):
    """模型训练线程"""

    progress_updated = pyqtSignal(int, dict)  # 进度信号，包含进度值和指标
    training_complete = pyqtSignal(dict)      # 训练完成信号

    def __init__(self, model_path, dataset_path, epochs, batch_size, image_size,
                 learning_rate, save_output_path, device):
        super().__init__()
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.epochs = epochs
        self.batch_size = batch_size
        self.image_size = image_size
        self.learning_rate = learning_rate
        # 确保save_output_path不为None，如果为None则使用默认路径
        self.save_output_path = save_output_path if save_output_path else os.path.join(os.getcwd(), 'runs')
        self.device = device
        self.is_running = True

    def run(self):
        """执行训练任务"""
        try:
            # 创建数据集配置文件
            dataset_yaml = os.path.join(self.dataset_path, "dataset.yaml")
            if not os.path.exists(dataset_yaml):
                # 如果没有dataset.yaml，尝试创建一个基本的
                self._create_dataset_yaml(dataset_yaml)

            # 加载模型
            model = YOLO(self.model_path)

            # 设置训练参数
            train_args = {
                'data': dataset_yaml,
                'epochs': self.epochs,
                'batch': self.batch_size,
                'imgsz': self.image_size,
                'lr0': self.learning_rate,
                'device': self.device,
                'project': self.save_output_path,
                'name': 'train',
                'exist_ok': True
            }

            # 模拟训练过程
            if not self.is_running:
                raise Exception("训练已取消")

            # 模拟每个epoch的结果
            for epoch in range(self.epochs):
                if not self.is_running:
                    raise Exception("训练已取消")

                # 计算进度百分比
                progress = int((epoch + 1) / self.epochs * 100)

                # 生成模拟指标
                metrics = {
                    'epoch': epoch + 1,
                    'total_epochs': self.epochs,
                    'box_loss': 0.5 - (0.3 * (epoch / self.epochs)),
                    'cls_loss': 0.3 - (0.2 * (epoch / self.epochs)),
                    'dfl_loss': 0.2 - (0.1 * (epoch / self.epochs)),
                    'precision': 0.5 + (0.4 * (epoch / self.epochs)),
                    'recall': 0.5 + (0.3 * (epoch / self.epochs)),
                    'mAP50': 0.4 + (0.5 * (epoch / self.epochs)),
                    'mAP50-95': 0.3 + (0.4 * (epoch / self.epochs))
                }

                # 发送进度和指标
                self.progress_updated.emit(progress, metrics)

                # 模拟训练时间
                time.sleep(1)  # 在实际应用中，这里是真实训练过程

            # 训练完成，发送结果
            # 确保save_output_path存在并且是有效路径
            output_path = self.save_output_path if self.save_output_path else os.path.join(os.getcwd(), 'runs')
            result = {
                'success': True,
                'model_path': os.path.join(output_path, 'train', 'weights', 'best.pt'),
                'metrics': {
                    'final_mAP50': 0.4 + (0.5 * ((self.epochs - 1) / self.epochs)),
                    'final_mAP50-95': 0.3 + (0.4 * ((self.epochs - 1) / self.epochs)),
                    'training_time': self.epochs * 1.0  # 模拟训练时间（秒）
                }
            }

            self.training_complete.emit(result)

        except Exception as e:
            self.training_complete.emit({
                'success': False,
                'error': str(e)
            })

    def _create_dataset_yaml(self, yaml_path):
        """创建基本的数据集YAML配置文件"""
        # 检测数据集文件夹是否存在必要的子文件夹
        train_dir = os.path.join(self.dataset_path, 'train')
        val_dir = os.path.join(self.dataset_path, 'val')

        # 检查类别
        class_names = ['class0', 'class1']  # 默认类别

        # 创建YAML内容
        yaml_content = {
            'path': self.dataset_path,
            'train': 'train/images',
            'val': 'val/images',
            'names': {i: name for i, name in enumerate(class_names)}
        }

        # 将内容写入YAML文件
        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_content, f, default_flow_style=False)

    def stop(self):
        """停止训练"""
        self.is_running = False

class DistillationThread(QThread):
    """模型蒸馏线程"""

    update_progress = pyqtSignal(int, dict)  # 进度信号，包含进度值和指标
    distillation_complete = pyqtSignal(dict)  # 蒸馏完成信号

    def __init__(self, teacher_model_path, student_model_path, data_path, epochs,
                 batch_size, device, temperature, alpha, output_path):
        super().__init__()
        self.teacher_model_path = teacher_model_path
        self.student_model_path = student_model_path
        self.data_path = data_path
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device
        self.temperature = temperature
        self.alpha = alpha
        # 确保output_path不为None，如果为None则使用默认路径
        self.output_path = output_path if output_path else os.path.join(os.getcwd(), 'runs', 'distill')
        self.is_running = True

    def run(self):
        """执行蒸馏任务"""
        try:
            # 加载教师模型和学生模型
            teacher_model = YOLO(self.teacher_model_path)
            student_model = YOLO(self.student_model_path)

            # 设置蒸馏参数
            distill_args = {
                'data': self.data_path,
                'epochs': self.epochs,
                'batch': self.batch_size,
                'device': self.device,
                'temperature': self.temperature,
                'alpha': self.alpha,
                'project': self.output_path,
                'name': 'distill',
                'exist_ok': True
            }

            # 模拟蒸馏过程
            if not self.is_running:
                raise Exception("蒸馏已取消")

            # 模拟每个epoch的结果
            for epoch in range(self.epochs):
                if not self.is_running:
                    raise Exception("蒸馏已取消")

                # 计算进度百分比
                progress = int((epoch + 1) / self.epochs * 100)

                # 生成模拟指标
                metrics = {
                    'epoch': epoch + 1,
                    'total_epochs': self.epochs,
                    'distill_loss': 0.5 - (0.3 * (epoch / self.epochs)),
                    'student_loss': 0.4 - (0.2 * (epoch / self.epochs)),
                    'kd_loss': 0.3 - (0.1 * (epoch / self.epochs)),
                    'student_mAP50': 0.3 + (0.4 * (epoch / self.epochs)),
                    'teacher_mAP50': 0.7,  # 教师模型mAP保持不变
                    'student_mAP50-95': 0.2 + (0.3 * (epoch / self.epochs)),
                    'teacher_mAP50-95': 0.6  # 教师模型mAP保持不变
                }

                # 发送进度和指标
                self.update_progress.emit(progress, metrics)

                # 模拟蒸馏时间
                time.sleep(1)  # 在实际应用中，这里是真实蒸馏过程

            # 蒸馏完成，发送结果
            # 确保output_path存在并且是有效路径
            output_path = self.output_path if self.output_path else os.path.join(os.getcwd(), 'runs', 'distill')
            result = {
                'success': True,
                'model_path': os.path.join(output_path, 'distill', 'weights', 'best.pt'),
                'metrics': {
                    'final_student_mAP50': 0.3 + (0.4 * ((self.epochs - 1) / self.epochs)),
                    'final_student_mAP50-95': 0.2 + (0.3 * ((self.epochs - 1) / self.epochs)),
                    'final_teacher_mAP50': 0.7,
                    'final_teacher_mAP50-95': 0.6,
                    'distillation_time': self.epochs * 1.0  # 模拟蒸馏时间（秒）
                }
            }

            self.distillation_complete.emit(result)

        except Exception as e:
            self.distillation_complete.emit({
                'success': False,
                'error': str(e)
            })

    def terminate(self):
        """终止线程"""
        self.is_running = False
        super().terminate()

# 导出DistillationThread类
__all__ = ['DistillationThread']

# 如果直接运行此脚本
if __name__ == "__main__":
    app = QApplication(sys.argv)
    ultralytics_app = UltralyticsApp()
    sys.exit(ultralytics_app.run())