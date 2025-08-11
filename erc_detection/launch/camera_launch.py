from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
from launch_ros.actions import PushRosNamespace
from launch.actions import GroupAction
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

import os

def generate_launch_description():
    package_name = 'ERC_detection' 

    erc_detection_left = Node(
        package=package_name,
        executable='ERC_detection_left.py',
        name='erc_detection_left',
        output='screen',
    )
    erc_detection_right = Node(
        package=package_name,
        executable='ERC_detection_right.py',
        name='erc_detection_right',
        output='screen',
    )

    return LaunchDescription([
        erc_detection_left,
        erc_detection_right
    ])
