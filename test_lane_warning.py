import os
import sys
import traceback

# 使 Qt 在无显示环境也能创建对象
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

print('TEST START')

try:
    import importlib.util
    from PyQt5.QtWidgets import QApplication

    MODULE_PATH = r'd:\PY\pythonProject1\ultralytics-main\ultralystic_modern_ui_dnew4.py'

    # Ensure both main and backup directories are on sys.path so imports like LaneSettingDialog work
    main_dir = r'd:\PY\pythonProject1\ultralytics-main'
    backup_dir = r'd:\PY\pythonProject1\ultralytics-main\backup'
    if main_dir not in sys.path:
        sys.path.insert(0, main_dir)
    if backup_dir not in sys.path:
        sys.path.insert(0, backup_dir)

    spec = importlib.util.spec_from_file_location('ui_mod', MODULE_PATH)
    ui_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ui_mod)

    app = QApplication(sys.argv)

    # 获取页面类
    PageClass = getattr(ui_mod, 'DangerousVehicleDetectionPage', None)
    if PageClass is None:
        print('无法找到 DangerousVehicleDetectionPage 类')
        sys.exit(2)

    page = PageClass()

    # 设置一个视频源占位，ID 1
    page.video_sources = {1: {'path': 'test', 'model_path': '', 'conf': 0.5}}

    # 确保 violations_text 可用
    if not hasattr(page, 'violations_text'):
        print('页面没有 violations_text 控件，无法继续测试')
        sys.exit(2)

    # 模拟发送包含 lane_warnings 的状态
    lane_warnings = {7: 2}  # 车辆ID 7 在禁用车道 2
    page.update_status_info(1, {'frame_count': 1, 'dangerous_objects': {}, 'detections': [], 'lane_warnings': lane_warnings})

    # 打印出 violations_text 的内容用于验证
    print('----- violations_text 内容开始 -----')
    print(page.violations_text.toPlainText())
    print('----- violations_text 内容结束 -----')

    # 退出
    app.quit()
except Exception:
    print('EXCEPTION RAISED')
    traceback.print_exc()
    sys.exit(1)
