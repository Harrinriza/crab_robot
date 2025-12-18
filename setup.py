from setuptools import setup
import os
from glob import glob

package_name = 'robot_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        
        # Launch Files
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        
        # Config Files (EKF)
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        
        # Map File
        (os.path.join('share', package_name), glob('obstacles.npy')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@todo.todo',
    description='Robot control package',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'hand_gesture_node = robot_control.hand_gesture_node:main',
            'arbitration_node = robot_control.arbitration_node:main',
            'ultrasonic_node = robot_control.ultrasonic_node:main',
            'imu_node = robot_control.imu_node:main',
            'pose_estimator_node = robot_control.pose_estimator_node:main',
            'serial_bridge_node = robot_control.serial_bridge_node:main',
        ],
    },
)
