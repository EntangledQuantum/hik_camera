"""
HIK Camera Simulator Package.

Provides a mock MvCameraControl_class module that replaces the real
Hikvision MVS SDK, allowing plc_camera.py and hik_camera.py to work
without physical camera hardware.

Quick start:
    export MVCAM_SDK_PATH=/path/to/this/directory
    export SIMCAM_VIDEO_PATH=/path/to/your/video.raw

Also provides MockHikCamera and SimulatedPLCCamera for direct use.
"""

from .mock_hik_camera import MockHikCamera
from .simulated_plc_camera import SimulatedPLCCamera

__all__ = ["MockHikCamera", "SimulatedPLCCamera"]
