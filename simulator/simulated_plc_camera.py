#!/usr/bin/env python3

"""
SimulatedPLCCamera — drop-in simulator for PLCCamera (plc_camera.py).

Reads frames from raw camera dumps (.raw) or standard video files and
presents them through the same interface as PLCCamera:
    start(), stop(), get_frame(), get_frame_size(), list_devices()

No MVS SDK or physical camera hardware required.

Example:
    from simulator import SimulatedPLCCamera

    settings = {
        "camera": {
            "industrial": {
                "video_path": "/path/to/video.raw",
                "pixel_format": "BayerGB8",
                "device_index": 0,
            }
        }
    }
    cam = SimulatedPLCCamera(settings)
    cam.start()
    frame = cam.get_frame()   # BGR numpy array, same as PLCCamera
    cam.stop()
"""

import os
import re
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


# Pixel format codes (matching PLCCamera's PIXEL_FORMAT_MAP)
PIXEL_FORMAT_MAP = {
    "Mono8":    0x01080001,
    "BayerGR8": 0x01080008,
    "BayerRG8": 0x01080009,
    "BayerGB8": 0x0108000A,
    "BayerBG8": 0x0108000B,
    "RGB8":     0x02180014,
    "BGR8":     0x02180015,
}

# Bayer demosaic codes → BGR (matching PLCCamera._convert_frame output)
BAYER_TO_BGR = {
    "BayerGR8": cv2.COLOR_BayerGR2BGR,
    "BayerRG8": cv2.COLOR_BayerRG2BGR,
    "BayerGB8": cv2.COLOR_BayerGB2BGR,
    "BayerBG8": cv2.COLOR_BayerBG2BGR,
}

# Regex to parse raw filename convention
_RAW_FILENAME_RE = re.compile(
    r"_w(?P<width>\d+)_h(?P<height>\d+)_p(?P<pixel_format>[A-Za-z0-9]+)_f(?P<fps>\d+)"
)


def _parse_raw_filename(path: str) -> dict:
    """Extract width, height, pixel_format, fps from a raw filename."""
    basename = os.path.basename(path)
    m = _RAW_FILENAME_RE.search(basename)
    if not m:
        raise ValueError(
            f"Cannot parse raw metadata from filename: {basename}\n"
            f"Expected pattern: *_w<W>_h<H>_p<PixelFormat>_f<FPS>.raw"
        )
    return {
        "width": int(m.group("width")),
        "height": int(m.group("height")),
        "pixel_format": m.group("pixel_format"),
        "fps": int(m.group("fps")),
    }


class SimulatedPLCCamera:
    """
    Drop-in replacement for PLCCamera that reads from video/raw files.

    Accepts the same settings dict structure as PLCCamera, with an
    additional key: camera.industrial.video_path

    Output format: BGR numpy array (uint8), same as PLCCamera.
    """

    def __init__(self, settings: dict):
        ind_cam_cfg = settings.get("camera", {}).get("industrial", {})

        # Video source path (required for simulation)
        self.video_path = ind_cam_cfg.get("video_path")
        if not self.video_path:
            raise ValueError(
                "SimulatedPLCCamera requires 'camera.industrial.video_path' in settings"
            )
        self.video_path = os.path.abspath(self.video_path)
        if not os.path.isfile(self.video_path):
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        self.device_index = ind_cam_cfg.get("device_index", 0)
        self.trigger_mode = ind_cam_cfg.get("trigger_mode", "off")
        self.pixel_format_name = ind_cam_cfg.get("pixel_format", "BayerGB8")
        self.pixel_format_value = PIXEL_FORMAT_MAP.get(self.pixel_format_name)
        self.fallback_color_order = ind_cam_cfg.get("fallback_color_order", "RGB").upper()
        self.loop = ind_cam_cfg.get("loop", True)

        # Determine source type
        self._is_raw_file = self.video_path.lower().endswith(".raw")
        if self._is_raw_file:
            meta = _parse_raw_filename(self.video_path)
            self._raw_width = meta["width"]
            self._raw_height = meta["height"]
            # Use filename pixel format if not explicitly set
            if "pixel_format" not in ind_cam_cfg:
                self.pixel_format_name = meta["pixel_format"]
                self.pixel_format_value = PIXEL_FORMAT_MAP.get(self.pixel_format_name)
            self._raw_fps = meta["fps"]
            # BayerXX8 = 1 byte/pixel, Mono8 = 1, RGB8/BGR8 = 3
            if self.pixel_format_name.startswith("Bayer") or self.pixel_format_name == "Mono8":
                self._bytes_per_pixel = 1
            else:
                self._bytes_per_pixel = 3
            self._frame_byte_size = self._raw_width * self._raw_height * self._bytes_per_pixel
        else:
            self._raw_fps = 30

        # State
        self._cam_cap: Optional[cv2.VideoCapture] = None
        self._raw_file_handle = None
        self._running = False
        self._grab_thread: Optional[threading.Thread] = None

        self.latest_frame: Optional[np.ndarray] = None
        self.frame_lock = threading.Lock()
        self.frame_width = 0
        self.frame_height = 0
        self.fps = float(self._raw_fps if self._is_raw_file else 30)
        self.is_running = False

        print(f"[SimulatedPLCCamera] Initialized: video={os.path.basename(self.video_path)}, "
              f"pixel_format={self.pixel_format_name}")

    def start(self):
        """Open video source and start the background grab thread."""
        if self._running:
            return

        if self._is_raw_file:
            self._raw_file_handle = open(self.video_path, "rb")
            file_size = os.path.getsize(self.video_path)
            total_frames = file_size // self._frame_byte_size
            self.frame_width = self._raw_width
            self.frame_height = self._raw_height
            print(f"[SimulatedPLCCamera] Raw file: {total_frames} frames, "
                  f"{self.frame_width}x{self.frame_height}, {self.pixel_format_name}")
        else:
            self._cam_cap = cv2.VideoCapture(self.video_path)
            if not self._cam_cap.isOpened():
                raise RuntimeError(f"Failed to open video: {self.video_path}")
            self.frame_width = int(self._cam_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.frame_height = int(self._cam_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = self._cam_cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = int(self._cam_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"[SimulatedPLCCamera] Video file: {total_frames} frames, "
                  f"{self.frame_width}x{self.frame_height}, {self.fps:.1f}fps")

        self._running = True
        self.is_running = True
        self._grab_thread = threading.Thread(
            target=self._grab_loop, daemon=True, name="sim-plc-camera-grab"
        )
        self._grab_thread.start()
        print("[SimulatedPLCCamera] Grabbing started")

    def stop(self):
        """Stop grabbing and release resources."""
        if not self._running:
            return

        self._running = False
        self.is_running = False

        if self._grab_thread:
            self._grab_thread.join(timeout=5.0)
            self._grab_thread = None

        if self._cam_cap is not None:
            self._cam_cap.release()
            self._cam_cap = None

        if self._raw_file_handle is not None:
            self._raw_file_handle.close()
            self._raw_file_handle = None

        print("[SimulatedPLCCamera] Stopped")

    def get_frame(self) -> Optional[np.ndarray]:
        """Get the latest grabbed frame as a BGR numpy array (same as PLCCamera)."""
        with self.frame_lock:
            return self.latest_frame.copy() if self.latest_frame is not None else None

    def get_frame_size(self) -> Tuple[int, int]:
        """Return (width, height) of captured frames."""
        return (self.frame_width, self.frame_height)

    # ------------------------------------------------------------------
    # Internal grab loop
    # ------------------------------------------------------------------
    def _grab_loop(self):
        """Background thread: continuously read frames at the target FPS."""
        frame_interval = 1.0 / max(self.fps, 1)
        _format_logged = False

        while self._running:
            t0 = time.time()

            frame = None
            if self._is_raw_file:
                frame = self._read_raw_frame()
            else:
                frame = self._read_video_frame()

            if frame is not None:
                with self.frame_lock:
                    self.latest_frame = frame
                    if not _format_logged:
                        _format_logged = True
                        print(f"[SimulatedPLCCamera] First frame: shape={frame.shape}, "
                              f"dtype={frame.dtype}")

            # Throttle to target FPS
            elapsed = time.time() - t0
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _read_raw_frame(self) -> Optional[np.ndarray]:
        """Read one raw frame and convert to BGR."""
        data = self._raw_file_handle.read(self._frame_byte_size)
        if len(data) < self._frame_byte_size:
            if self.loop:
                self._raw_file_handle.seek(0)
                data = self._raw_file_handle.read(self._frame_byte_size)
                if len(data) < self._frame_byte_size:
                    return None
            else:
                self._running = False
                return None

        arr = np.frombuffer(data, dtype=np.uint8)
        h, w = self._raw_height, self._raw_width

        # Convert to BGR based on pixel format (matching PLCCamera._convert_frame)
        if self.pixel_format_name in BAYER_TO_BGR:
            bayer = arr[:w * h].reshape((h, w))
            frame = cv2.cvtColor(bayer, BAYER_TO_BGR[self.pixel_format_name])
        elif self.pixel_format_name == "Mono8":
            mono = arr[:w * h].reshape((h, w))
            frame = cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)
        elif self.pixel_format_name == "BGR8":
            frame = arr[:w * h * 3].reshape((h, w, 3)).copy()
        elif self.pixel_format_name == "RGB8":
            rgb = arr[:w * h * 3].reshape((h, w, 3))
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        else:
            # Fallback: treat as single-channel
            if len(arr) == w * h:
                mono = arr.reshape((h, w))
                frame = cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)
            elif len(arr) == w * h * 3:
                frame = arr.reshape((h, w, 3)).copy()
            else:
                return None

        return frame

    def _read_video_frame(self) -> Optional[np.ndarray]:
        """Read one frame from a standard video file."""
        ret, frame = self._cam_cap.read()
        if not ret:
            if self.loop:
                self._cam_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self._cam_cap.read()
                if not ret:
                    return None
            else:
                self._running = False
                return None
        return frame  # Already BGR from OpenCV

    # ------------------------------------------------------------------
    # Device listing (matches PLCCamera.list_devices interface)
    # ------------------------------------------------------------------
    def list_devices(self):
        """Return a fake device list with one simulated camera."""
        return [
            {
                "index": 0,
                "type": "GigE",
                "model": "SimulatedHikCamera",
                "ip": "192.168.1.100",
            }
        ]
