#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
多摄像头跟踪模块
基于AIC21-MTMC项目的跨摄像头车辆跟踪原理
"""

import cv2
import numpy as np
import time
import os
from collections import defaultdict, deque
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TrackInfo:
    """跟踪信息类，存储车辆的跟踪信息"""
    def __init__(self, track_id, camera_id, bbox, class_name, frame_id, confidence=0.0):
        self.global_id = None  # 全局ID，跨摄像头唯一
        self.track_id = track_id  # 单摄像头内的跟踪ID
        self.camera_id = camera_id  # 摄像头ID
        self.bbox = bbox  # 边界框 [x1, y1, x2, y2]
        self.class_name = class_name  # 类别名称
        self.first_seen = time.time()  # 首次出现时间
        self.last_seen = time.time()  # 最后出现时间
        self.frame_id = frame_id  # 帧ID
        self.confidence = confidence  # 置信度
        self.features = []  # 特征向量列表，用于跨摄像头匹配
        self.camera_history = [camera_id]  # 摄像头历史
        self.camera_times = {camera_id: time.time()}  # 每个摄像头的时间记录 {camera_id: timestamp}
        self.position_history = [self._get_center(bbox)]  # 位置历史
        self.time_history = [time.time()]  # 时间历史
        self.speed = 0.0  # 速度，单位km/h
        self.status = "active"  # 状态：active, lost, matched
        self.ttl = 30  # 生存时间，帧数
        self.match_score = 0.0  # 匹配分数
        self.route_match = False  # 是否匹配预定路线
        self.route_violation = False  # 是否违反预定路线
        self.timeout_violation = False  # 是否超时违规
        self.expected_next_camera = None  # 预期的下一个摄像头
        self.expected_arrival_time = None  # 预期到达下一个摄像头的时间
        self.completed_path = []  # 已完成的路径
        self.route_completed = False  # 是否完成了整个路线
        self.current_route = None  # 当前正在走的路线

    def _get_center(self, bbox):
        """获取边界框中心点"""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def update(self, bbox, frame_id, confidence=None, camera_id=None):
        """更新跟踪信息"""
        self.bbox = bbox
        self.last_seen = time.time()
        self.frame_id = frame_id
        if confidence is not None:
            self.confidence = confidence

        # 如果摄像头ID发生变化，更新摄像头历史和时间记录
        if camera_id is not None and camera_id != self.camera_id:
            # 记录旧摄像头的离开时间
            self.camera_times[self.camera_id] = self.last_seen

            # 更新当前摄像头
            self.camera_id = camera_id
            self.camera_history.append(camera_id)
            self.camera_times[camera_id] = time.time()

            # 更新已完成的路径
            if len(self.camera_history) >= 2:
                # 添加从上一个摄像头到当前摄像头的路径
                prev_camera = self.camera_history[-2]
                self.completed_path.append((prev_camera, camera_id))

                # 检查是否完成了路线
                self._check_route_completion()

            # 重置超时违规标志，因为已经到达新摄像头
            self.timeout_violation = False
            self.expected_next_camera = None
            self.expected_arrival_time = None

        self.position_history.append(self._get_center(bbox))
        self.time_history.append(time.time())
        self.ttl = 30  # 重置生存时间
        self.status = "active"

    def _check_route_completion(self):
        """检查是否完成了路线"""
        # 如果没有当前路线，无法检查
        if self.current_route is None:
            return

        # 获取当前路线
        route = self.current_route

        # 如果当前摄像头是路线的最后一个摄像头，则路线完成
        if self.camera_id == route[-1]:
            self.route_completed = True
            logger.info(f"全局ID{self.global_id}完成了路线 {' -> '.join(map(str, route))}")

        # 如果当前摄像头在路线中，检查是否已经经过了所有摄像头
        try:
            # 找到当前摄像头在路线中的位置
            current_idx = route.index(self.camera_id)

            # 检查是否经过了路线中的所有摄像头
            all_cameras_visited = True
            for i, camera in enumerate(route):
                if camera not in self.camera_history and i <= current_idx:
                    all_cameras_visited = False
                    break

            # 如果经过了所有摄像头并且到达了终点，设置路线完成
            if all_cameras_visited and current_idx == len(route) - 1:
                self.route_completed = True
                logger.info(f"全局ID{self.global_id}完成了路线 {' -> '.join(map(str, route))}")
        except ValueError:
            # 当前摄像头不在路线中
            pass

        # 限制历史记录长度
        if len(self.position_history) > 50:
            self.position_history.pop(0)
            self.time_history.pop(0)

    def calculate_speed(self, real_world_scale=0.1):
        """计算速度（km/h）"""
        if len(self.position_history) < 2:
            return 0.0

        # 获取最近两个位置和时间
        pos1 = self.position_history[-2]
        pos2 = self.position_history[-1]
        t1 = self.time_history[-2]
        t2 = self.time_history[-1]

        # 计算像素距离
        pixel_dist = np.sqrt((pos2[0] - pos1[0])**2 + (pos2[1] - pos1[1])**2)

        # 转换为实际距离（米）
        real_dist = pixel_dist * real_world_scale

        # 计算时间差（秒）
        time_diff = t2 - t1

        if time_diff > 0:
            # 计算速度（米/秒）
            speed_mps = real_dist / time_diff

            # 转换为km/h
            speed_kmh = speed_mps * 3.6

            # 平滑处理
            self.speed = self.speed * 0.7 + speed_kmh * 0.3

        return self.speed

    def is_lost(self, max_ttl=30):
        """检查是否丢失"""
        return self.ttl <= 0

    def decrease_ttl(self):
        """减少生存时间"""
        self.ttl -= 1
        if self.ttl <= 0:
            self.status = "lost"
        return self.ttl

class MultiCameraTracker:
    """多摄像头跟踪器"""
    def __init__(self, max_age=30, min_similarity=0.6, timeout_minutes=1.0,initial_lanes=None):
        self.max_age = max_age  # 最大跟踪年龄（帧数）
        self.min_similarity = min_similarity  # 最小相似度阈值
        self.timeout_minutes = timeout_minutes  # 超时时间（分钟）

        self.next_global_id = 1  # 下一个可用的全局ID
        self.tracks = {}  # 全局跟踪字典 {global_id: TrackInfo}
        self.camera_tracks = defaultdict(dict)  # 每个摄像头的跟踪 {camera_id: {track_id: global_id}}

        self.lost_tracks = {}  # 丢失的跟踪 {global_id: TrackInfo}
        self.inactive_tracks = {}  # 不活跃的跟踪 {global_id: TrackInfo}

        self.routes = []  # 预定路线列表 [[camera_id1, camera_id2, ...], ...]
        self.route_violations = []  # 路线违规记录 [(global_id, expected_camera, actual_camera, time), ...]
        self.timeout_violations = []  # 超时违规记录 [(global_id, expected_camera, time), ...]

        self.frame_count = defaultdict(int)  # 每个摄像头的帧计数
        self.disabled_lanes = initial_lanes if initial_lanes is not None else {}

    def register_path(self, camera_path):
        """注册预定路线"""
        if not camera_path or not isinstance(camera_path, list):
            return False

        # 确保路径中的摄像头ID是有效的
        if any(not isinstance(cam_id, int) or cam_id <= 0 for cam_id in camera_path):
            return False

        self.routes.append(camera_path)
        logger.info(f"注册路线: {' -> '.join(map(str, camera_path))}")
        return True

    def clear_routes(self):
        """清除所有预定路线"""
        self.routes = []
        self.route_violations = []
        self.timeout_violations = []

        # 重置所有跟踪对象的路线违规和超时违规标志
        for global_id, track in self.tracks.items():
            track.route_violation = False
            track.timeout_violation = False
            track.expected_next_camera = None
            track.expected_arrival_time = None

        logger.info("清除所有预定路线")
        return True

    def update(self, camera_id, detections, frame_id):
        """更新跟踪状态

        Args:
            camera_id: 摄像头ID
            detections: 检测结果列表，每个元素是字典 {'bbox': [x1, y1, x2, y2], 'class': class_name, 'track_id': track_id, 'conf': confidence}
            frame_id: 帧ID

        Returns:
            更新后的跟踪结果
        """
        # 更新帧计数
        self.frame_count[camera_id] += 1

        # 只筛选出危险类别的车辆，不包括其他类别
        dangerous_detections = [d for d in detections if d.get('class') == 'dangerous' and 'track_id' in d]

        # 更新现有跟踪
        updated_track_ids = set()
        for det in dangerous_detections:
            track_id = det['track_id']
            bbox = det['bbox']
            confidence = det.get('conf', 0.5)

            # 检查该摄像头中是否已有此track_id的全局ID映射
            if track_id in self.camera_tracks[camera_id]:
                global_id = self.camera_tracks[camera_id][track_id]

                # 更新现有跟踪
                if global_id in self.tracks:
                    self.tracks[global_id].update(bbox, frame_id, confidence, camera_id)
                    updated_track_ids.add(track_id)

                    # 检查是否完成路线
                    self.tracks[global_id]._check_route_completion()
                elif global_id in self.lost_tracks:
                    # 恢复丢失的跟踪
                    track_info = self.lost_tracks[global_id]
                    track_info.update(bbox, frame_id, confidence, camera_id)
                    self.tracks[global_id] = track_info
                    del self.lost_tracks[global_id]
                    updated_track_ids.add(track_id)

                    # 检查是否完成路线
                    self.tracks[global_id]._check_route_completion()
            else:
                # 新的跟踪，尝试与丢失的跟踪匹配
                matched = False

                # 创建新的跟踪信息，类别固定为'dangerous'
                new_track = TrackInfo(track_id, camera_id, bbox, 'dangerous', frame_id, confidence)

                # 尝试与丢失的跟踪匹配
                best_match_id = None
                best_match_score = 0

                for lost_id, lost_track in list(self.lost_tracks.items()):
                    # 检查是否符合预定路线
                    route_match = self._check_route_match(lost_track.camera_history, camera_id)

                    # 如果有匹配的路线，增加匹配分数
                    if route_match:
                        match_score = 0.8  # 基础匹配分数

                        # 考虑时间因素
                        time_diff = time.time() - lost_track.last_seen
                        if time_diff < 5.0:  # 5秒内的匹配给予更高权重
                            match_score += 0.2 * (1 - time_diff / 5.0)

                        if match_score > best_match_score:
                            best_match_score = match_score
                            best_match_id = lost_id

                if best_match_id is not None and best_match_score > self.min_similarity:
                    # 匹配成功，恢复丢失的跟踪
                    matched = True
                    global_id = best_match_id
                    self.lost_tracks[global_id].update(bbox, frame_id, confidence, camera_id)
                    self.lost_tracks[global_id].status = "matched"
                    self.tracks[global_id] = self.lost_tracks[global_id]
                    del self.lost_tracks[global_id]
                    self.camera_tracks[camera_id][track_id] = global_id
                    updated_track_ids.add(track_id)

                    logger.info(f"摄像头{camera_id}中的轨迹{track_id}与全局ID{global_id}匹配成功")

                if not matched:
                    # 创建新的全局跟踪
                    global_id = self.next_global_id
                    self.next_global_id += 1

                    new_track.global_id = global_id
                    self.tracks[global_id] = new_track
                    self.camera_tracks[camera_id][track_id] = global_id
                    updated_track_ids.add(track_id)

                    # 尝试预测下一个摄像头
                    current_camera = new_track.camera_id
                    next_camera, current_route = self._find_next_camera_in_routes(current_camera)

                    # 更新当前路线
                    if current_route is not None:
                        new_track.current_route = current_route

                    logger.info(f"创建新的全局ID{global_id}，对应摄像头{camera_id}中的轨迹{track_id}")

        # 处理未更新的跟踪
        for track_id, global_id in list(self.camera_tracks[camera_id].items()):
            if track_id not in updated_track_ids and global_id in self.tracks:
                # 减少生存时间
                ttl = self.tracks[global_id].decrease_ttl()

                if ttl <= 0:
                    # 移至丢失的跟踪
                    self.lost_tracks[global_id] = self.tracks[global_id]
                    del self.tracks[global_id]
                    del self.camera_tracks[camera_id][track_id]

                    logger.info(f"全局ID{global_id}（摄像头{camera_id}中的轨迹{track_id}）已丢失")

        # 检查路线违规
        self._check_route_violations()

        # 检查超时违规
        self._check_timeout_violations()

        # 预测下一个摄像头和到达时间
        self._predict_next_cameras()

        # 返回当前摄像头的跟踪结果
        return {global_id: track for global_id, track in self.tracks.items()
                if track.camera_id == camera_id}

    def _check_route_match(self, camera_history, current_camera):
        """检查摄像头序列是否匹配任何预定路线"""
        if not self.routes:
            return True  # 如果没有预定路线，则默认匹配

        # 构建完整的摄像头序列
        full_sequence = camera_history + [current_camera]

        for route in self.routes:
            # 检查序列是否是路线的子序列
            if self._is_subsequence(full_sequence, route):
                return True

        return False

    def _is_subsequence(self, seq, pattern):
        """检查seq是否是pattern的子序列"""
        if len(seq) > len(pattern):
            return False

        # 检查seq中的元素是否按顺序出现在pattern中
        i, j = 0, 0
        while i < len(seq) and j < len(pattern):
            if seq[i] == pattern[j]:
                i += 1
            j += 1

        return i == len(seq)

    def _check_route_violations(self):
        """检查路线违规"""
        if not self.routes:
            return  # 如果没有预定路线，则不检查违规

        for global_id, track in self.tracks.items():
            camera_history = track.camera_history

            if len(camera_history) < 2:
                continue  # 至少需要两个摄像头才能检查路线

            # 检查摄像头序列是否违反任何预定路线
            valid_route = False
            for route in self.routes:
                # 检查序列是否是路线的有效子序列
                if self._is_valid_sequence(camera_history, route):
                    valid_route = True
                    break

            if not valid_route:
                # 记录违规
                track.route_violation = True

                # 添加到违规记录
                violation = (global_id, "unknown", camera_history[-1], time.time())
                self.route_violations.append(violation)

                logger.warning(f"全局ID{global_id}违反预定路线: {' -> '.join(map(str, camera_history))}")

    def _check_timeout_violations(self):
        """检查超时违规"""
        current_time = time.time()

        # 检查所有活跃跟踪的超时情况
        for global_id, track in self.tracks.items():
            if track.expected_next_camera is not None and track.expected_arrival_time is not None:
                # 如果已经超过预期到达时间，标记为超时违规
                if current_time > track.expected_arrival_time and not track.timeout_violation:
                    track.timeout_violation = True

                    # 添加到超时违规记录
                    violation = (global_id, track.expected_next_camera, current_time)
                    self.timeout_violations.append(violation)

                    logger.warning(f"全局ID{global_id}超时违规: 未在预期时间内到达摄像头{track.expected_next_camera}")

        # 检查丢失的跟踪的超时情况
        for global_id, track in self.lost_tracks.items():
            if track.expected_next_camera is not None and track.expected_arrival_time is not None:
                # 如果已经超过预期到达时间，标记为超时违规
                if current_time > track.expected_arrival_time and not track.timeout_violation:
                    track.timeout_violation = True

                    # 添加到超时违规记录
                    violation = (global_id, track.expected_next_camera, current_time)
                    self.timeout_violations.append(violation)

                    logger.warning(f"全局ID{global_id}超时违规: 未在预期时间内到达摄像头{track.expected_next_camera}")

    def _predict_next_cameras(self):
        """预测每个跟踪对象的下一个摄像头和预期到达时间"""
        if not self.routes:
            return  # 如果没有预定路线，则不预测

        # 处理活跃跟踪
        for global_id, track in self.tracks.items():
            # 如果还没有预测下一个摄像头，或者已经到达了预期的摄像头
            if track.expected_next_camera is None or track.camera_id == track.expected_next_camera:
                # 尝试预测下一个摄像头
                current_camera = track.camera_id
                next_camera, current_route = self._find_next_camera_in_routes(current_camera)

                # 更新当前路线
                if current_route is not None:
                    track.current_route = current_route

                if next_camera is not None:
                    # 设置预期的下一个摄像头
                    track.expected_next_camera = next_camera

                    # 计算预期到达时间（当前时间 + 超时时间）
                    track.expected_arrival_time = time.time() + (self.timeout_minutes * 60)

                    logger.info(f"全局ID{global_id}预期从摄像头{current_camera}移动到摄像头{next_camera}")
                else:
                    # 如果没有下一个摄像头，可能是已经到达路线的终点
                    # 路线完成检查已移动到TrackInfo类中
                    track._check_route_completion()

        # 处理丢失的跟踪
        for global_id, track in self.lost_tracks.items():
            # 如果还没有预测下一个摄像头
            if track.expected_next_camera is None:
                # 尝试预测下一个摄像头
                current_camera = track.camera_id
                next_camera, current_route = self._find_next_camera_in_routes(current_camera)

                # 更新当前路线
                if current_route is not None:
                    track.current_route = current_route

                if next_camera is not None:
                    # 设置预期的下一个摄像头
                    track.expected_next_camera = next_camera

                    # 计算预期到达时间（当前时间 + 超时时间）
                    track.expected_arrival_time = time.time() + (self.timeout_minutes * 60)

                    logger.info(f"全局ID{global_id}预期从摄像头{current_camera}移动到摄像头{next_camera}")
                else:
                    # 如果没有下一个摄像头，可能是已经到达路线的终点
                    # 路线完成检查已移动到TrackInfo类中
                    track._check_route_completion()

    # 路线完成检查已移动到TrackInfo类中

    def _find_next_camera_in_routes(self, current_camera):
        """在预定路线中查找当前摄像头的下一个摄像头

        Returns:
            tuple: (下一个摄像头ID, 当前路线)
        """
        for route in self.routes:
            try:
                # 在路线中查找当前摄像头的位置
                idx = route.index(current_camera)

                # 如果不是路线的最后一个摄像头，返回下一个和当前路线
                if idx < len(route) - 1:
                    return route[idx + 1], route
                else:
                    # 如果是路线的最后一个摄像头，返回None和当前路线
                    return None, route
            except ValueError:
                # 当前摄像头不在这条路线中
                continue

        # 如果没有找到下一个摄像头，返回None和None
        return None, None

    def _is_valid_sequence(self, seq, pattern):
        """检查seq是否是pattern的有效子序列（顺序正确）"""
        if not seq:
            return True

        # 找到seq中每个元素在pattern中的位置
        positions = []
        for cam in seq:
            try:
                pos = pattern.index(cam)
                positions.append(pos)
            except ValueError:
                return False  # 如果摄像头不在路线中，则无效

        # 检查位置是否单调递增
        return positions == sorted(positions)

    def get_active_tracks(self):
        """获取活跃的跟踪"""
        return self.tracks

    def get_lost_tracks(self):
        """获取丢失的跟踪"""
        return self.lost_tracks

    def get_route_violations(self):
        """获取路线违规记录"""
        return self.route_violations

    def get_timeout_violations(self):
        """获取超时违规记录"""
        return self.timeout_violations

    def get_completed_paths(self):
        """获取所有跟踪对象的已完成路径"""
        completed_paths = {}
        for global_id, track in self.tracks.items():
            if track.completed_path or track.current_route:
                # 计算未经过的路径
                remaining_route = []
                if track.current_route:
                    # 找到当前摄像头在路线中的位置
                    try:
                        current_idx = track.current_route.index(track.camera_id)
                        # 如果不是最后一个摄像头，计算剩余路径
                        if current_idx < len(track.current_route) - 1:
                            remaining_route = track.current_route[current_idx+1:]
                    except ValueError:
                        # 如果当前摄像头不在路线中，则整个路线都是未经过的
                        remaining_route = track.current_route

                completed_paths[global_id] = {
                    'paths': track.completed_path,
                    'route_completed': track.route_completed,
                    'current_route': track.current_route,
                    'camera_history': track.camera_history,
                    'remaining_route': remaining_route,
                    'at_end': track.camera_id == track.current_route[-1] if track.current_route else False
                }
        return completed_paths

    def get_incomplete_paths(self):
        """获取所有跟踪对象的未完成路径"""
        incomplete_paths = {}
        for global_id, track in self.tracks.items():
            # 如果有预期的下一个摄像头，则这是一个未完成的路径
            if track.expected_next_camera is not None:
                # 当前摄像头到预期下一个摄像头的路径
                current_path = (track.camera_id, track.expected_next_camera)

                # 计算剩余时间
                remaining_time = 0
                if track.expected_arrival_time is not None:
                    remaining_time = max(0, track.expected_arrival_time - time.time())

                # 计算未经过的路径
                remaining_route = []
                if track.current_route:
                    # 找到当前摄像头在路线中的位置
                    try:
                        current_idx = track.current_route.index(track.camera_id)
                        # 如果不是最后一个摄像头，计算剩余路径
                        if current_idx < len(track.current_route) - 1:
                            remaining_route = track.current_route[current_idx+1:]
                    except ValueError:
                        # 如果当前摄像头不在路线中，则整个路线都是未经过的
                        remaining_route = track.current_route

                incomplete_paths[global_id] = {
                    'path': current_path,
                    'remaining_time': remaining_time,
                    'camera_history': track.camera_history,
                    'timeout_violation': track.timeout_violation,
                    'expected_next_camera': track.expected_next_camera,
                    'current_route': track.current_route,
                    'remaining_route': remaining_route,
                    'paths': track.completed_path
                }
        return incomplete_paths

    def get_routes(self):
        """获取所有预定路线"""
        return self.routes

    def get_camera_tracks(self, camera_id):
        """获取指定摄像头的跟踪"""
        return {global_id: track for global_id, track in self.tracks.items()
                if track.camera_id == camera_id}

    def clear(self):
        """清除所有跟踪数据"""
        self.tracks = {}
        self.camera_tracks = {}
        self.next_global_id = 1
        self.track_history = {}
        # 保留路线设置
        # self.routes = []d
    def update_disabled_lanes(self, lanes_data):
        """动态更新禁用车道信息"""
        self.disabled_lanes = lanes_data
        print(f"MultiCameraTracker: 禁用车道信息已更新，共 {len(self.disabled_lanes)} 条车道数据")    

class MultiCameraVideoProcessor:
    """多摄像头视频处理器"""
    def __init__(self, model_path, camera_count=3, conf=0.25):
        self.model_path = model_path
        self.camera_count = camera_count
        self.conf = conf

        self.captures = {}  # 视频捕获对象 {camera_id: cv2.VideoCapture}
        self.frame_sizes = {}  # 视频帧尺寸 {camera_id: (width, height)}

        self.multi_tracker = MultiCameraTracker()  # 多摄像头跟踪器

        # 参数设置
        self.data_path = None  # 数据文件路径
        self.focal_length = 0.012  # 相机焦距，单位米
        self.speed_threshold = 80.0  # 超速阈值，单位km/h
        self.congestion_threshold = 10  # 拥堵阈值

        # 统计信息
        self.vehicle_counts = defaultdict(lambda: defaultdict(int))  # {camera_id: {'total': 0, 'car': 0, ...}}
        self.traffic_flow = defaultdict(int)  # {camera_id: flow_rate}
        self.congestion_status = defaultdict(lambda: "未知")  # {camera_id: status}

    def set_video_source(self, camera_id, source):
        """设置视频源

        Args:
            camera_id: 摄像头ID
            source: 视频源路径或摄像头索引
        """
        # 如果是数字字符串，转换为整数（摄像头索引）
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        # 关闭现有的捕获对象
        if camera_id in self.captures:
            self.captures[camera_id].release()

        # 创建新的捕获对象
        self.captures[camera_id] = cv2.VideoCapture(source)

        # 获取视频帧尺寸
        width = int(self.captures[camera_id].get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.captures[camera_id].get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_sizes[camera_id] = (width, height)

        return self.captures[camera_id].isOpened()

    def register_path(self, camera_path):
        """注册预定路线"""
        return self.multi_tracker.register_path(camera_path)

    def initialize(self):
        """初始化处理器"""
        # 检查视频源是否已设置
        if not self.captures:
            logger.error("未设置视频源")
            return False

        # 检查视频源是否可用
        for camera_id, cap in self.captures.items():
            if not cap.isOpened():
                logger.error(f"无法打开摄像头{camera_id}的视频源")
                return False

        return True

    def process_frame(self, model, camera_id, frame):
        """处理单帧视频

        Args:
            model: YOLO模型
            camera_id: 摄像头ID
            frame: 视频帧

        Returns:
            processed_frame: 处理后的帧
            detections: 检测结果
        """
        # 帧计数
        frame_id = self.multi_tracker.frame_count[camera_id]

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

        # 为每个检测添加跟踪ID
        # 使用简单的帧内ID分配
        next_temp_id = 1
        for i, det in enumerate(detections):
            detections[i]['track_id'] = next_temp_id
            next_temp_id += 1

        # 更新多摄像头跟踪器
        tracks = self.multi_tracker.update(camera_id, detections, frame_id)

        # 更新统计信息
        self._update_statistics(camera_id, detections)

        # 绘制检测结果
        processed_frame = self._draw_detections(frame.copy(), detections, tracks)

        return processed_frame, detections

    def _update_statistics(self, camera_id, detections):
        """更新统计信息"""
        # 重置计数
        self.vehicle_counts[camera_id] = defaultdict(int)

        # 统计各类车辆数量
        for det in detections:
            class_name = det['class']
            self.vehicle_counts[camera_id]['total'] += 1
            self.vehicle_counts[camera_id][class_name] += 1

        # 更新拥堵状态
        if self.vehicle_counts[camera_id]['total'] > self.congestion_threshold:
            self.congestion_status[camera_id] = "拥堵"
        elif self.vehicle_counts[camera_id]['total'] > self.congestion_threshold // 2:
            self.congestion_status[camera_id] = "较拥堵"
        else:
            self.congestion_status[camera_id] = "畅通"

    def _draw_detections(self, frame, detections, tracks):
        """绘制检测结果"""
        # 颜色配置
        colors = {
            'car': (0, 255, 0),       # 绿色
            'bus': (255, 0, 0),       # 蓝色
            'van': (0, 0, 255),       # 红色
            'truck': (255, 255, 0),   # 青色
            'dangerous': (0, 0, 255)  # 红色
        }

        # 绘制普通车辆
        for det in detections:
            if det['class'] != 'dangerous':
                class_name = det['class']
                x1, y1, x2, y2 = [int(c) for c in det['bbox']]
                color = colors.get(class_name, (255, 255, 255))

                # 绘制中心点和类别
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)
                cv2.circle(frame, (center_x, center_y), 5, color, -1)
                cv2.putText(frame, class_name, (center_x + 10, center_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # 绘制危险车辆和跟踪信息
        for global_id, track in tracks.items():
            x1, y1, x2, y2 = [int(c) for c in track.bbox]

            # 绘制边界框
            color = (0, 0, 255)  # 红色
            if track.route_violation:
                color = (0, 0, 128)  # 深红色，表示违反路线

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # 显示全局ID和摄像头历史
            camera_history = '->'.join(map(str, track.camera_history[-3:]))  # 显示最近3个摄像头
            label = f"ID:{global_id} Cam:{camera_history}"

            # 如果有速度信息，显示速度
            if track.speed > 0:
                label += f" {track.speed:.1f}km/h"

                # 如果超速，添加警告
                if track.speed > self.speed_threshold:
                    label += " [超速]"

            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return frame

    def get_statistics(self, camera_id=None):
        """获取统计信息"""
        if camera_id is not None:
            return {
                'vehicle_counts': dict(self.vehicle_counts[camera_id]),
                'congestion_status': self.congestion_status[camera_id],
                'traffic_flow': self.traffic_flow.get(camera_id, 0)
            }
        else:
            # 返回所有摄像头的统计信息
            stats = {}
            for cam_id in self.captures.keys():
                stats[cam_id] = {
                    'vehicle_counts': dict(self.vehicle_counts[cam_id]),
                    'congestion_status': self.congestion_status[cam_id],
                    'traffic_flow': self.traffic_flow.get(cam_id, 0)
                }
            return stats
