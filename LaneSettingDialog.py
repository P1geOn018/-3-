from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox, QSpinBox, QLineEdit, QMessageBox, QWidget, QDialogButtonBox, QFormLayout, QListWidget, QListWidgetItem)
from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QBrush
from PyQt5.QtCore import Qt, QPoint, QPointF
import cv2
import numpy as np
import random



class LaneInfoDialog(QDialog):
    def __init__(self, video_sources, initial_vehicle_number=1, initial_target_video_id=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("车道信息")
        self.video_sources = video_sources
        self.initial_vehicle_number = initial_vehicle_number
        self.initial_target_video_id = initial_target_video_id
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)

        form_layout = QFormLayout()

        self.vehicle_number_input = QSpinBox()
        self.vehicle_number_input.setRange(1, 9999)
        self.vehicle_number_input.setValue(self.initial_vehicle_number)
        form_layout.addRow("车辆编号:", self.vehicle_number_input)

        self.target_video_combo = QComboBox()
        self.target_video_combo.addItem("无", None) # 添加“无”选项
        for video_id, source_info in self.video_sources.items():
            display_name = f"视频源 {video_id}: {source_info['path']}"
            self.target_video_combo.addItem(display_name, video_id)
        
        # 设置初始选中项
        if self.initial_target_video_id is not None:
            index = self.target_video_combo.findData(self.initial_target_video_id)
            if index != -1:
                self.target_video_combo.setCurrentIndex(index)

        form_layout.addRow("车道通向视频源:", self.target_video_combo)

        layout.addLayout(form_layout)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def get_vehicle_number(self):
        return self.vehicle_number_input.value()

    def get_target_video_id(self):
        return self.target_video_combo.currentData()
    
class LaneSettingDialog(QDialog):
    def __init__(self, video_sources, existing_lanes=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("车道设置")
        self.setMinimumSize(900, 700)
        self.video_sources = video_sources  # 传入的视频源列表，格式为 {video_id: {\"path\": path, ...}}
        self.current_video_id = None
        self.current_frame = None
        self.current_lane_points = [] # 当前正在绘制的车道点
        self.all_lanes_data = existing_lanes if existing_lanes is not None else [] # 存储所有车道数据
        self.drawing_mode = False
        self.selected_point_index = -1 # 用于拖动点

        self.setup_ui()
        self.load_initial_lanes()

    def setup_ui(self):
        main_layout = QHBoxLayout(self)

        # 左侧：视频帧显示和操作
        left_panel = QVBoxLayout()

        # 视频源选择和帧显示区域
        video_selection_layout = QHBoxLayout()
        
        # 视频源选择下拉框
        self.video_source_combo = QComboBox()
        self.video_source_combo.addItem("请选择视频源", None)
        for video_id, source_info in self.video_sources.items():
            display_name = f"视频源 {video_id}: {source_info['path']}"
            self.video_source_combo.addItem(display_name, video_id)
        self.video_source_combo.currentIndexChanged.connect(self.load_video_frame)
        video_selection_layout.addWidget(QLabel("选择视频源:"))
        video_selection_layout.addWidget(self.video_source_combo)
        
        left_panel.addLayout(video_selection_layout)

        # 视频帧显示区域
        self.video_frame_label = QLabel("请选择视频源以显示帧")
        self.video_frame_label.setAlignment(Qt.AlignCenter)
        self.video_frame_label.setStyleSheet("background-color: #333; border: 1px solid #555; color: #bbb;")
        self.video_frame_label.setMinimumSize(640, 480)
        self.video_frame_label.mousePressEvent = self.frame_mouse_press
        self.video_frame_label.mouseMoveEvent = self.frame_mouse_move
        self.video_frame_label.mouseReleaseEvent = self.frame_mouse_release
        left_panel.addWidget(self.video_frame_label)

        # 操作按钮区域
        control_layout = QHBoxLayout()
        self.add_lane_button = QPushButton("添加车道")
        self.add_lane_button.clicked.connect(self.start_drawing_lane)
        self.add_lane_button.setEnabled(False) # 初始禁用，选择视频源后启用
        control_layout.addWidget(self.add_lane_button)

        self.complete_lane_button = QPushButton("完成")
        self.complete_lane_button.clicked.connect(self.complete_lane)
        self.complete_lane_button.setEnabled(False) # 初始禁用
        control_layout.addWidget(self.complete_lane_button)

        self.clear_current_lane_button = QPushButton("清除当前车道")
        self.clear_current_lane_button.clicked.connect(self.clear_current_lane_points)
        self.clear_current_lane_button.setEnabled(False) # 初始禁用
        control_layout.addWidget(self.clear_current_lane_button)

        left_panel.addLayout(control_layout)

        main_layout.addLayout(left_panel)

        # 右侧：已设置车道列表和对话框按钮
        right_panel = QVBoxLayout()

        # 已设置车道列表
        self.lanes_list_widget = QListWidget()
        self.lanes_list_widget.setStyleSheet("background-color: #2d2d2d; color: white;")
        self.lanes_list_widget.itemSelectionChanged.connect(self.on_lane_selected)
        right_panel.addWidget(QLabel("已设置车道:"))
        right_panel.addWidget(self.lanes_list_widget)

        # 列表操作按钮
        list_buttons_layout = QHBoxLayout()
        self.edit_lane_button = QPushButton("编辑选中车道")
        self.edit_lane_button.clicked.connect(self.edit_selected_lane)
        self.edit_lane_button.setEnabled(False)
        list_buttons_layout.addWidget(self.edit_lane_button)

        self.remove_lane_button = QPushButton("移除选中车道")
        self.remove_lane_button.clicked.connect(self.remove_selected_lane)
        self.remove_lane_button.setEnabled(False)
        list_buttons_layout.addWidget(self.remove_lane_button)

        # 添加禁用/启用车道按钮
        self.toggle_disable_button = QPushButton("禁用选中车道")
        self.toggle_disable_button.clicked.connect(self.toggle_selected_lane_disabled)
        self.toggle_disable_button.setEnabled(False)
        list_buttons_layout.addWidget(self.toggle_disable_button)

        right_panel.addLayout(list_buttons_layout)

        # 对话框按钮
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        right_panel.addWidget(button_box)

        main_layout.addLayout(right_panel)

    def load_initial_lanes(self):
        """加载并显示已有的车道数据"""
        self.lanes_list_widget.clear()
        for lane_data in self.all_lanes_data:
            self.add_lane_to_list(lane_data)

    def add_lane_to_list(self, lane_data):
        video_id = lane_data['video_id']
        lane_id = lane_data['lane_id']
        vehicle_number = lane_data['vehicle_number']
        target_video_id = lane_data['target_video_id']
        color = lane_data['color']
        disabled = lane_data.get('disabled', False)  # 获取禁用状态，默认为False

        target_display = f"视频源 {target_video_id}" if target_video_id else "无"
        item_text = f"视频源 {video_id} - 车道 {lane_id} (车辆: {vehicle_number}, 通向: {target_display})"
        if disabled:
            item_text += " [已禁用]"
        
        item = QListWidgetItem(item_text)
        item.setData(Qt.UserRole, lane_data) # 存储完整车道数据
        
        # 如果车道被禁用，显示为红色，否则使用原有颜色
        if disabled:
            item.setForeground(QColor(255, 0, 0))  # 红色
        else:
            item.setForeground(QColor(color[0], color[1], color[2]))  # 设置列表项颜色
            
        self.lanes_list_widget.addItem(item)

    def on_lane_selected(self):
        selected_items = self.lanes_list_widget.selectedItems()
        if selected_items:
            self.edit_lane_button.setEnabled(True)
            self.remove_lane_button.setEnabled(True)
            self.toggle_disable_button.setEnabled(True)  # 启用禁用/启用按钮
            
            # 更新按钮文本显示
            selected_lane_data = selected_items[0].data(Qt.UserRole)
            disabled = selected_lane_data.get('disabled', False)
            self.toggle_disable_button.setText("启用选中车道" if disabled else "禁用选中车道")
            
            # 可以在这里加载选中车道的点到 current_lane_points 并显示
            self.current_video_id = selected_lane_data['video_id']
            self.video_source_combo.setCurrentIndex(self.video_source_combo.findData(self.current_video_id))
            # 确保视频帧已加载
            if self.current_frame is None:
                self.load_video_frame() # 重新加载帧以显示车道
            self.current_lane_points = [QPoint(p[0], p[1]) for p in selected_lane_data['points']]
            self.display_frame(self.current_frame)
        else:
            self.edit_lane_button.setEnabled(False)
            self.remove_lane_button.setEnabled(False)
            self.toggle_disable_button.setEnabled(False)
            self.toggle_disable_button.setText("禁用选中车道")  # 重置按钮文本
            self.current_lane_points = []
            self.display_frame(self.current_frame) # 清除显示

    def edit_selected_lane(self):
        selected_items = self.lanes_list_widget.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "警告", "请选择要编辑的车道。")
            return
        
        selected_item = selected_items[0]
        lane_data_to_edit = selected_item.data(Qt.UserRole)

        # 弹出输入框让用户编辑车辆编号和车道通向的视频源方向
        dialog = LaneInfoDialog(self.video_sources, lane_data_to_edit['vehicle_number'], lane_data_to_edit['target_video_id'], self)
        if dialog.exec_() == QDialog.Accepted:
            lane_data_to_edit['vehicle_number'] = dialog.get_vehicle_number()
            lane_data_to_edit['target_video_id'] = dialog.get_target_video_id()
            
            # 更新列表显示
            self.all_lanes_data[self.all_lanes_data.index(lane_data_to_edit)] = lane_data_to_edit # 更新数据
            self.lanes_list_widget.clear()
            self.load_initial_lanes() # 重新加载所有车道以更新显示
            self.display_frame(self.current_frame) # 重新绘制以更新信息

    def remove_selected_lane(self):
        selected_items = self.lanes_list_widget.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "警告", "请选择要移除的车道。")
            return
        
        reply = QMessageBox.question(self, '确认移除', '确定要移除选中的车道吗？', QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            selected_item = selected_items[0]
            lane_data_to_remove = selected_item.data(Qt.UserRole)
            self.all_lanes_data.remove(lane_data_to_remove)
            self.lanes_list_widget.takeItem(self.lanes_list_widget.row(selected_item))
            self.current_lane_points = [] # 清除当前显示的车道点
            self.display_frame(self.current_frame) # 重新绘制以清除已移除的车道

    def load_video_frame(self):
        self.current_video_id = self.video_source_combo.currentData()
        self.clear_current_lane_points() # 切换视频源时清除当前正在绘制的点
        self.add_lane_button.setEnabled(self.current_video_id is not None)

        if self.current_video_id is not None:
            video_path = self.video_sources[self.current_video_id]['path']
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    self.current_frame = frame
                    self.display_frame(frame)
                else:
                    self.video_frame_label.setText("无法读取视频帧")
                    self.current_frame = None
                cap.release()
            else:
                self.video_frame_label.setText("无法打开视频源")
                self.current_frame = None
        else:
            self.video_frame_label.setText("请选择视频源以显示帧")
            self.current_frame = None

    def display_frame(self, frame):
        if frame is None:
            self.video_frame_label.clear()
            return

        display_frame = frame.copy()

        # 绘制所有已保存的车道
        for lane_data in self.all_lanes_data:
            if lane_data['video_id'] == self.current_video_id:
                points = [QPoint(p[0], p[1]) for p in lane_data['points']]
                color = lane_data['color']
                disabled = lane_data.get('disabled', False)  # 获取禁用状态
                
                if len(points) == 4:
                    # 如果车道被禁用，使用红色绘制，否则使用原有颜色
                    lane_color = (0, 0, 255) if disabled else color  # 红色或原有颜色
                    
                    # 绘制填充区域
                    overlay = display_frame.copy()
                    pts = np.array([[p.x(), p.y()] for p in points], np.int32)
                    pts = pts.reshape((-1, 1, 2))
                    cv2.fillPoly(overlay, [pts], (lane_color[0], lane_color[1], lane_color[2]))
                    alpha = 0.3 if not disabled else 0.5  # 禁用时使用更高的透明度
                    display_frame = cv2.addWeighted(overlay, alpha, display_frame, 1 - alpha, 0)

                    # 绘制边框
                    cv2.polylines(display_frame, [pts], True, (lane_color[0], lane_color[1], lane_color[2]), 2)

        # 绘制当前正在绘制的车道点和线
        for i, point in enumerate(self.current_lane_points):
            cv2.circle(display_frame, (point.x(), point.y()), 5, (0, 255, 255), -1) # 黄色点表示当前绘制
            if i > 0:
                cv2.line(display_frame, (self.current_lane_points[i-1].x(), self.current_lane_points[i-1].y()), (point.x(), point.y()), (0, 255, 255), 2) # 黄色线
        
        # 如果有4个点，绘制当前车道的填充和边框
        if len(self.current_lane_points) == 4:
            overlay = display_frame.copy()
            pts = np.array([[p.x(), p.y()] for p in self.current_lane_points], np.int32)
            pts = pts.reshape((-1, 1, 2))
            # 使用一个临时颜色，例如白色，或者随机生成一个
            temp_color = (255, 255, 255) # 临时白色
            cv2.fillPoly(overlay, [pts], temp_color)
            alpha = 0.3 # 透明度
            display_frame = cv2.addWeighted(overlay, alpha, display_frame, 1 - alpha, 0)
            cv2.polylines(display_frame, [pts], True, temp_color, 2)

        # 转换为QImage并显示
        h, w, ch = display_frame.shape
        bytes_per_line = ch * w
        q_image = QImage(display_frame.data, w, h, bytes_per_line, QImage.Format_BGR888)
        pixmap = QPixmap.fromImage(q_image)
        self.video_frame_label.setPixmap(pixmap.scaled(self.video_frame_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def start_drawing_lane(self):
        if self.current_frame is None:
            QMessageBox.warning(self, "警告", "请先选择一个视频源并确保能读取到帧。")
            return
        self.current_lane_points = []
        self.drawing_mode = True
        self.add_lane_button.setEnabled(False)
        self.complete_lane_button.setEnabled(False)
        self.clear_current_lane_button.setEnabled(True)
        QMessageBox.information(self, "提示", "请在视频帧上点击左键选择四个点来定义车道。")

    def frame_mouse_press(self, event):
        if self.current_frame is None: return

        # 将鼠标点击位置映射到原始帧坐标
        original_x, original_y = self.map_mouse_to_frame_coords(event.pos())

        if self.drawing_mode and event.button() == Qt.LeftButton:
            if len(self.current_lane_points) < 4:
                self.current_lane_points.append(QPoint(original_x, original_y))
                self.display_frame(self.current_frame)

                if len(self.current_lane_points) == 4:
                    self.drawing_mode = False
                    self.complete_lane_button.setEnabled(True)
                    QMessageBox.information(self, "提示", "已选择四个点，请点击'完成'按钮。")
            else:
                QMessageBox.warning(self, "警告", "已选择四个点，请点击'完成'按钮或'清除当前车道'重新选择。")
        elif not self.drawing_mode and event.button() == Qt.LeftButton:
            # 尝试选择已绘制车道上的点进行拖动
            for i, p in enumerate(self.current_lane_points):
                if (QPoint(original_x, original_y) - p).manhattanLength() < 10: # 10像素容差
                    self.selected_point_index = i
                    break

    def frame_mouse_move(self, event):
        if self.current_frame is None: return

        if self.drawing_mode and event.buttons() == Qt.LeftButton and self.current_lane_points:
            # 如果正在拖动最后一个点
            if len(self.current_lane_points) > 0 and len(self.current_lane_points) <= 4:
                original_x, original_y = self.map_mouse_to_frame_coords(event.pos())
                self.current_lane_points[-1] = QPoint(original_x, original_y)
                self.display_frame(self.current_frame)
        elif self.selected_point_index != -1 and event.buttons() == Qt.LeftButton:
            # 拖动已选中的点
            original_x, original_y = self.map_mouse_to_frame_coords(event.pos())
            self.current_lane_points[self.selected_point_index] = QPoint(original_x, original_y)
            self.display_frame(self.current_frame)

    def frame_mouse_release(self, event):
        if event.button() == Qt.LeftButton:
            self.selected_point_index = -1 # 释放鼠标时取消点选择

    def map_mouse_to_frame_coords(self, mouse_pos):
        """将鼠标在QLabel上的位置映射到原始视频帧的坐标"""
        label_size = self.video_frame_label.size()
        pixmap = self.video_frame_label.pixmap()
        if pixmap is None: return 0, 0
        pixmap_size = pixmap.size()

        # 计算缩放后的图像在QLabel中的实际显示区域
        scaled_pixmap = pixmap.scaled(label_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        x_offset = (label_size.width() - scaled_pixmap.width()) / 2
        y_offset = (label_size.height() - scaled_pixmap.height()) / 2

        # 将鼠标点击坐标转换为缩放后的图像坐标
        mouse_x = mouse_pos.x() - x_offset
        mouse_y = mouse_pos.y() - y_offset

        # 将缩放后的图像坐标转换为原始帧坐标
        original_x = int(mouse_x * (self.current_frame.shape[1] / scaled_pixmap.width()))
        original_y = int(mouse_y * (self.current_frame.shape[0] / scaled_pixmap.height()))

        # 边界检查
        original_x = max(0, min(original_x, self.current_frame.shape[1] - 1))
        original_y = max(0, min(original_y, self.current_frame.shape[0] - 1))

        return original_x, original_y

    def clear_current_lane_points(self):
        self.current_lane_points = []
        self.drawing_mode = False
        self.add_lane_button.setEnabled(self.current_video_id is not None)
        self.complete_lane_button.setEnabled(False)
        self.clear_current_lane_button.setEnabled(False)
        self.display_frame(self.current_frame) # 重新显示不带点的帧

    def toggle_selected_lane_disabled(self):
        """切换选中车道的禁用状态"""
        selected_items = self.lanes_list_widget.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "警告", "请选择要操作的车道。")
            return

        selected_item = selected_items[0]
        lane_data = selected_item.data(Qt.UserRole)
        
        # 切换禁用状态
        disabled = not lane_data.get('disabled', False)
        lane_data['disabled'] = disabled
        
        # 更新数据列表中的对应项
        for i, data in enumerate(self.all_lanes_data):
            if data['lane_id'] == lane_data['lane_id'] and data['video_id'] == lane_data['video_id']:
                self.all_lanes_data[i] = lane_data
                break
        
        # 更新列表项显示
        target_display = f"视频源 {lane_data['target_video_id']}" if lane_data['target_video_id'] else "无"
        item_text = f"视频源 {lane_data['video_id']} - 车道 {lane_data['lane_id']} (车辆: {lane_data['vehicle_number']}, 通向: {target_display})"
        if disabled:
            item_text += " [已禁用]"
            selected_item.setForeground(QColor(255, 0, 0))  # 红色
        else:
            color = lane_data['color']
            selected_item.setForeground(QColor(color[0], color[1], color[2]))  # 原有颜色
            
        selected_item.setText(item_text)
        selected_item.setData(Qt.UserRole, lane_data)  # 重要：更新存储在列表项中的数据
        self.toggle_disable_button.setText("启用选中车道" if disabled else "禁用选中车道")
        
        # 重新显示帧以更新车道颜色
        self.display_frame(self.current_frame)
        
        QMessageBox.information(self, "提示", f"车道已{'禁用' if disabled else '启用'}")

    def complete_lane(self):
        if len(self.current_lane_points) != 4:
            QMessageBox.warning(self, "警告", "请选择四个点来定义车道。")
            return

        # 弹出输入框让用户输入车辆编号和车道通向的视频源方向
        dialog = LaneInfoDialog(self.video_sources, parent=self)
        if dialog.exec_() == QDialog.Accepted:
            vehicle_number = dialog.get_vehicle_number()
            target_video_id = dialog.get_target_video_id()
            
            # 生成随机颜色
            color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

            # 生成唯一的车道ID
            lane_id = len(self.all_lanes_data) + 1
            while any(l['lane_id'] == lane_id and l['video_id'] == self.current_video_id for l in self.all_lanes_data):
                lane_id += 1

            lane_data = {
                "video_id": self.current_video_id,
                "lane_id": lane_id,
                "points": [[p.x(), p.y()] for p in self.current_lane_points],
                "vehicle_number": vehicle_number,
                "target_video_id": target_video_id,
                "color": color,
                "disabled": False  # 默认不禁用
            }
            self.all_lanes_data.append(lane_data)
            self.add_lane_to_list(lane_data)
            self.clear_current_lane_points() # 清除当前绘制状态，准备添加下一个车道
            QMessageBox.information(self, "车道信息", "车道已成功添加。您可以继续添加更多车道。")
        else:
            QMessageBox.information(self, "取消", "车道信息输入已取消。")

    def get_all_lanes_data(self):
        return self.all_lanes_data
