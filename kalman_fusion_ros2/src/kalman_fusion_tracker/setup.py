import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'kalman_fusion_tracker'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@example.com',
    description='Tracker Kalman LiDAR + YOLO + IMU',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'tracker_node = kalman_fusion_tracker.tracker_node:main',
        ],
    },
)
