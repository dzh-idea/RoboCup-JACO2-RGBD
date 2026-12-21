"""Fixed-base Kinova RGB-D pick and place. Importing this module has no ROS side effects."""

from pkgutil import extend_path

# Keep catkin-generated robocup_grasp.srv visible when running from source.
__path__ = extend_path(__path__, __name__)
