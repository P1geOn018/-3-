from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QSizePolicy
from PyQt5.QtCore import Qt, QPoint, QSize, QRect, QSettings, QTimer
from PyQt5.QtGui import QPainter, QColor, QPen, QFont, QFontMetrics, QCursor


class ResizableDraggableWidget(QWidget):
    """可调整大小和位置的控件"""

    def __init__(self, widget_id, parent=None):
        super(ResizableDraggableWidget, self).__init__(parent)
        self.widget_id = widget_id  # 用于保存和加载设置
        self.setObjectName(f"resizable_widget_{widget_id}")

        # 设置无边框窗口
        self.setWindowFlags(Qt.FramelessWindowHint)

        # 初始化变量
        self.dragging = False
        self.resizing = False
        self.drag_position = QPoint()
        self.resize_start_pos = QPoint()
        self.resize_start_size = QSize()
        self.resize_handle_size = 20  # 调整大小的手柄区域大小

        # 设置最小尺寸
        self.setMinimumSize(300, 200)

        # 创建主布局
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(10, 10, 10, 10)

        # 设置样式
        self.setStyleSheet("""
            background-color: #2d2d2d;
            border-radius: 5px;
            border: 1px solid #3d3d3d;
        """)

        # 设置鼠标跟踪
        self.setMouseTracking(True)

        # 加载保存的位置和大小
        self.load_geometry()

    def add_widget(self, widget):
        """添加子控件到布局中"""
        self.main_layout.addWidget(widget)

    def paintEvent(self, event):
        """绘制控件"""
        super().paintEvent(event)

        # 创建画笔
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # 绘制整体边框
        painter.setPen(QPen(QColor("#1e88e5"), 2))
        painter.drawRect(0, 0, self.width()-1, self.height()-1)

        # # 绘制左上角拖动区域
        # painter.setPen(QPen(QColor("#1e88e5"), 2))
        # painter.drawRect(0, 0, self.resize_handle_size, self.resize_handle_size)

        # 绘制右下角调整大小区域
        painter.setPen(QPen(QColor("#4caf50"), 2))
        painter.drawRect(
            self.width() - self.resize_handle_size,
            self.height() - self.resize_handle_size,
            self.resize_handle_size,
            self.resize_handle_size
        )

    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if event.button() == Qt.LeftButton:
            # # 检查是否在左上角拖动区域
            # if QRect(0, 0, self.resize_handle_size, self.resize_handle_size).contains(event.pos()):
            #     self.dragging = True
            #     self.drag_position = event.globalPos() - self.frameGeometry().topLeft()
            #     event.accept()

            # # 检查是否在右下角调整大小区域
            if QRect(
                self.width() - self.resize_handle_size,
                self.height() - self.resize_handle_size,
                self.resize_handle_size,
                self.resize_handle_size
            ).contains(event.pos()):
                self.resizing = True
                self.resize_start_pos = event.globalPos()
                self.resize_start_size = self.size()
                event.accept()
            else:
                # 只要不是在缩放手柄区域，都允许拖动
                self.dragging = True
                self.drag_position = event.globalPos() - self.frameGeometry().topLeft()
                event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        """鼠标移动事件"""
        try:
            # 更新鼠标指针形状
            if QRect(0, 0, self.resize_handle_size, self.resize_handle_size).contains(event.pos()):
                self.setCursor(Qt.SizeAllCursor)
            elif QRect(
                self.width() - self.resize_handle_size,
                self.height() - self.resize_handle_size,
                self.resize_handle_size,
                self.resize_handle_size
            ).contains(event.pos()):
                self.setCursor(Qt.SizeFDiagCursor)
            else:
                self.setCursor(Qt.ArrowCursor)

            # 处理拖动
            if self.dragging:
                self.move(event.globalPos() - self.drag_position)
                event.accept()
                return

            # 处理调整大小
            elif self.resizing:
                delta = event.globalPos() - self.resize_start_pos
                new_width = max(self.minimumWidth(), self.resize_start_size.width() + delta.x())
                new_height = max(self.minimumHeight(), self.resize_start_size.height() + delta.y())
                self.resize(new_width, new_height)

                # 不在每次移动时都调整字体大小，而是使用定时器延迟调整
                # 这样可以减少计算量
                if not hasattr(self, '_resize_timer'):
                    self._resize_timer = QTimer()
                    self._resize_timer.setSingleShot(True)
                    self._resize_timer.timeout.connect(self.adjust_font_sizes)

                # 重置定时器
                self._resize_timer.stop()
                self._resize_timer.start(100)  # 100毫秒后调整字体大小

                event.accept()
                return

            # 如果不是拖动或调整大小，则交给父类处理
            super().mouseMoveEvent(event)
        except Exception as e:
            print(f"Error in mouseMoveEvent: {e}")
            # 出错时重置状态
            self.dragging = False
            self.resizing = False

    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        try:
            if event.button() == Qt.LeftButton:
                was_resizing = self.resizing

                if self.dragging or self.resizing:
                    self.dragging = False
                    self.resizing = False

                    # 如果是调整大小，则在释放鼠标时调整字体大小
                    if was_resizing:
                        # 取消定时器
                        if hasattr(self, '_resize_timer') and self._resize_timer.isActive():
                            self._resize_timer.stop()
                        # 直接调整字体大小
                        self.adjust_font_sizes()

                    # 保存位置和大小
                    self.save_geometry()

                    event.accept()
                    return

                super().mouseReleaseEvent(event)
        except Exception as e:
            print(f"Error in mouseReleaseEvent: {e}")
            self.dragging = False
            self.resizing = False

    def adjust_font_sizes(self):
        """根据控件大小调整字体大小"""
        try:
            # 获取控件大小
            width = self.width()
            height = self.height()

            # 计算基础字体大小 (使用更简单的计算方式)
            base_font_size = max(8, min(14, int((width + height) / 100)))

            # 找到所有需要调整字体的标签
            labels = self.findChildren(QLabel)

            # 直接设置字体大小，避免递归
            for label in labels:
                font = label.font()
                font.setPointSize(base_font_size)
                label.setFont(font)
        except Exception as e:
            print(f"Error in adjust_font_sizes: {e}")

    def save_geometry(self):
        """保存控件的位置和大小"""
        settings = QSettings("Ultralytics", "GUI")
        settings.setValue(f"widget_{self.widget_id}_pos", self.pos())
        settings.setValue(f"widget_{self.widget_id}_size", self.size())

    def load_geometry(self):
        """加载控件的位置和大小"""
        settings = QSettings("Ultralytics", "GUI")
        pos = settings.value(f"widget_{self.widget_id}_pos")
        size = settings.value(f"widget_{self.widget_id}_size")

        if pos:
            self.move(pos)

        if size:
            self.resize(size)
            self.adjust_font_sizes()
