import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/vboxuser/eflux_ws/src/eflux_ros2/install/eflux_ros2'
