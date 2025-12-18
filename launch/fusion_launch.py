import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    pkg_name = 'robot_control'
    pkg_share = get_package_share_directory(pkg_name)

    ekf_config_path = os.path.join(pkg_share, 'config', 'ekf.yaml')

    return LaunchDescription([
        Node(
            package='robot_localization',
            executable='ekf_node',
            name='ekf_filter_node',
            output='screen',
            parameters=[ekf_config_path],
        ),


        Node(package=pkg_name, executable='serial_bridge_node', name='serial_bridge'),
        Node(package=pkg_name, executable='imu_node', name='imu_node'),
        Node(package=pkg_name, executable='ultrasonic_node', name='ultrasonic'),
        Node(package=pkg_name, executable='pose_estimator_node', name='pose_estimator'),
        Node(package=pkg_name, executable='hand_gesture_node', name='hand_gesture'),
        Node(package=pkg_name, executable='arbitration_node', name='arbitration'),
    ])
