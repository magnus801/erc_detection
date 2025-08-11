from setuptools import setup
import os
from glob import glob

package_name = 'erc_detection'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join(package_name, 'launch', '*.py'))),
        (os.path.join('share', package_name, 'Yolo_models'), glob(os.path.join(package_name, 'Yolo_models', '*'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Your Name',
    maintainer_email='you@example.com',
    description='ERC detection models and scripts',
    license='Apache License 2.0',
    entry_points={
        'console_scripts': [
            'erc_detection_left = ERC_detection.ERC_detection_left:main',
            'erc_detection_right = ERC_detection.ERC_detection_right:main',
            'camera_inference = ERC_detection.camera_inference:main',
        ],
    },
)

