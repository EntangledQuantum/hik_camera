#!/usr/bin/env python3

"""
MockHikCamera — drop-in simulator for hik_camera.HikCamera.

Reads frames from raw camera dumps (.raw) or standard video files (.mp4, .avi)
and presents them through the same public API as HikCamera, including
context-manager usage, get_frame(), robust_get_frame(), etc.

No MVS SDK or physical camera hardware required.

Raw file naming convention (from HIK MVS recorder):
    Video_<timestamp>_w<WIDTH>_h<HEIGHT>_p<PixelFormat>_f<FPS>.raw

Example:
    from simulator import MockHikCamera

    cam = MockHikCamera("/path/to/Video_..._w1280_h1024_pBayerGB8_f51.raw")
    with cam:
        for _ in range(10):
            img = cam.robust_get_frame()
            print(img.shape, img.dtype)
"""

import ctypes
import os
import re
import time
from threading import Lock
from typing import Any, Optional

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Lightweight stand-in for hik.MV_FRAME_OUT_INFO_EX
# ---------------------------------------------------------------------------
class _FrameInfo:
    """Minimal struct mirroring stFrameInfo.nHeight / nWidth."""

    __slots__ = ("nHeight", "nWidth")

    def __init__(self, h: int = 0, w: int = 0):
        self.nHeight = h
        self.nWidth = w


# ---------------------------------------------------------------------------
# Pixel-format helpers
# ---------------------------------------------------------------------------
# Maps pixel-format string → (bytes_per_pixel, is_bayer, cv2_demosaic_code)
_PIXEL_FORMATS = {
    # 8-bit Bayer patterns  (1 byte/pixel)
    "BayerGB8": (1, True, cv2.COLOR_BayerGB2RGB),
    "BayerGR8": (1, True, cv2.COLOR_BayerGR2RGB),
    "BayerRG8": (1, True, cv2.COLOR_BayerRG2RGB),
    "BayerBG8": (1, True, cv2.COLOR_BayerBG2RGB),
    # Mono
    "Mono8":    (1, False, None),
    # RGB / BGR  (3 bytes/pixel)
    "RGB8Packed": (3, False, None),
    "RGB8":       (3, False, None),
    "BGR8":       (3, False, None),
}

# Regex to parse the raw filename convention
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


class MockHikCamera:
    """
    Drop-in replacement for hik_camera.HikCamera that reads from video/raw files.

    Supports:
        - Raw camera dumps (.raw) with metadata in filename
        - Standard video files (.mp4, .avi, .mkv, etc.) via OpenCV

    Mirrors the HikCamera public API:
        __enter__ / __exit__  (context manager)
        get_frame()           → np.ndarray
        robust_get_frame()    → np.ndarray
        get_frame_with_config()
        get_shape()           → tuple
        save()                → str
        ip (property)
        is_raw (property)
        get_all_ips() (classmethod)
    """

    # Class-level, matches HikCamera
    continuous_adjust_exposure_cams = {}
    _continuous_adjust_exposure_thread_on = False

    def __init__(
        self,
        video_path: str,
        ip: str = "192.168.1.100",
        host_ip: str = "192.168.1.1",
        fps: Optional[float] = None,
        loop: bool = True,
        pixel_format: Optional[str] = None,
        setting_items: dict = None,
        config: dict = None,
    ):
        """
        Args:
            video_path:    Path to a .raw dump or a standard video file.
            ip:            Fake IP address for this simulated camera.
            host_ip:       Fake host IP.
            fps:           Playback FPS (None = use file metadata or 30).
            loop:          Whether to loop the video when it reaches the end.
            pixel_format:  Override pixel format.  For .raw files this is
                           auto-detected from the filename.  For video files
                           defaults to "RGB8Packed".
            setting_items: Ignored (HikCamera compat).
            config:        Ignored (HikCamera compat).
        """
        self.video_path = os.path.abspath(video_path)
        if not os.path.isfile(self.video_path):
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        self._ip = ip
        self.host_ip = host_ip
        self.loop = loop
        self.setting_items = setting_items
        self.config = config

        self.lock = Lock()
        self.is_open = False
        self.last_time_get_frame = 0
        self.TIMEOUT_MS = 40000

        # Determine source type
        self._is_raw_file = self.video_path.lower().endswith(".raw")

        if self._is_raw_file:
            meta = _parse_raw_filename(self.video_path)
            self._raw_width = meta["width"]
            self._raw_height = meta["height"]
            self._raw_pixel_format = pixel_format or meta["pixel_format"]
            self._fps = fps or meta["fps"] or 30
            fmt_info = _PIXEL_FORMATS.get(self._raw_pixel_format)
            if fmt_info is None:
                raise ValueError(
                    f"Unsupported pixel format: {self._raw_pixel_format}. "
                    f"Supported: {list(_PIXEL_FORMATS.keys())}"
                )
            self._bytes_per_pixel, self._is_bayer, self._demosaic_code = fmt_info
            self._frame_byte_size = (
                self._raw_width * self._raw_height * self._bytes_per_pixel
            )
            self.pixel_format = self._raw_pixel_format
        else:
            self.pixel_format = pixel_format or "RGB8Packed"
            self._fps = fps or 30
            self._is_bayer = False
            self._demosaic_code = None

        # These get populated in __enter__
        self.data_buf = None
        self.stFrameInfo = _FrameInfo()
        self.nPayloadSize = 0
        self.shape = None
        self.bit = 0

        # Internal video state
        self._cap: Optional[cv2.VideoCapture] = None
        self._raw_file = None
        self._raw_mmap = None
        self._frame_index = 0
        self._total_frames = 0
        self._last_frame_time = 0.0

        print(f"[MockHikCamera] Initialized: video={os.path.basename(self.video_path)}, "
              f"ip={self._ip}, pixel_format={self.pixel_format}")

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------
    def __enter__(self) -> "MockHikCamera":
        """Open the video source and prepare buffers (mirrors HikCamera.__enter__)."""
        if self._is_raw_file:
            self._raw_file = open(self.video_path, "rb")
            file_size = os.path.getsize(self.video_path)
            self._total_frames = file_size // self._frame_byte_size

            h, w = self._raw_height, self._raw_width
            channels = self._bytes_per_pixel
        else:
            self._cap = cv2.VideoCapture(self.video_path)
            if not self._cap.isOpened():
                raise RuntimeError(f"Failed to open video: {self.video_path}")
            self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

            # Read one frame to get dimensions
            ret, frame = self._cap.read()
            if not ret:
                raise RuntimeError(f"Cannot read first frame from: {self.video_path}")
            h, w = frame.shape[:2]
            channels = 3  # OpenCV always gives BGR (3 channels)
            # Reset to start
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Payload = total bytes in one frame (as camera would report)
        self.nPayloadSize = h * w * channels
        # Allocate ctypes buffer (same as HikCamera)
        self.data_buf = (ctypes.c_ubyte * self.nPayloadSize)()
        # Frame info struct
        self.stFrameInfo = _FrameInfo(h=h, w=w)
        self.shape = (h, w, channels) if channels > 1 else (h, w)
        self.bit = self.nPayloadSize * 8 // h // w

        self._frame_index = 0
        self.is_open = True

        print(f"[MockHikCamera] Opened: {self._total_frames} frames, "
              f"{w}x{h}, {self.bit}bpp, {self._fps}fps")
        return self

    def __exit__(self, *args) -> None:
        """Release video resources (mirrors HikCamera.__exit__)."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._raw_file is not None:
            self._raw_file.close()
            self._raw_file = None
        self.is_open = False
        print("[MockHikCamera] Closed")

    def __del__(self):
        """Cleanup (mirrors HikCamera.__del__ without SDK destroy)."""
        try:
            if self._cap is not None:
                self._cap.release()
            if self._raw_file is not None:
                self._raw_file.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Core frame acquisition  (override points)
    # ------------------------------------------------------------------
    def _get_one_frame_to_buf(self) -> None:
        """
        Read next frame into self.data_buf (mirrors HikCamera._get_one_frame_to_buf).

        For .raw files: reads raw bytes directly.
        For video files: reads BGR frame, converts to RGB, copies to buffer.
        """
        if self._is_raw_file:
            self._read_raw_frame()
        else:
            self._read_video_frame()
        self.last_time_get_frame = time.time()

    def _read_raw_frame(self) -> None:
        """Read a raw frame from the .raw dump file."""
        data = self._raw_file.read(self._frame_byte_size)
        if len(data) < self._frame_byte_size:
            # End of file — loop or raise
            if self.loop:
                self._raw_file.seek(0)
                self._frame_index = 0
                data = self._raw_file.read(self._frame_byte_size)
                if len(data) < self._frame_byte_size:
                    raise RuntimeError("Raw file appears empty after loop reset")
            else:
                raise StopIteration("End of raw video file reached")

        # Copy raw bytes into the ctypes buffer
        ctypes.memmove(self.data_buf, data, self._frame_byte_size)
        self._frame_index += 1

    def _read_video_frame(self) -> None:
        """Read a frame from a standard video file via OpenCV."""
        ret, frame = self._cap.read()
        if not ret:
            if self.loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._frame_index = 0
                ret, frame = self._cap.read()
                if not ret:
                    raise RuntimeError("Video file appears empty after loop reset")
            else:
                raise StopIteration("End of video file reached")

        # OpenCV gives BGR — convert to RGB to match HikCamera's RGB8Packed
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        flat = rgb.flatten()
        ctypes.memmove(self.data_buf, flat.ctypes.data, len(flat))
        self._frame_index += 1

    # ------------------------------------------------------------------
    # get_frame — exact copy of HikCamera.get_frame logic
    # ------------------------------------------------------------------
    def get_frame_with_config(self) -> None:
        """Frame acquisition (mirrors HikCamera.get_frame_with_config)."""
        # FPS throttle — sleep if we're going too fast
        now = time.time()
        min_interval = 1.0 / self._fps
        elapsed = now - self._last_frame_time
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        self._get_one_frame_to_buf()
        self._last_frame_time = time.time()

    def get_frame(self) -> np.ndarray:
        """
        Get a frame (mirrors HikCamera.get_frame exactly).

        For raw files: returns the raw Bayer/Mono numpy array.
        For video files: returns RGB numpy array.
        """
        stFrameInfo = self.stFrameInfo
        self.get_frame_with_config()

        h, w = stFrameInfo.nHeight, stFrameInfo.nWidth
        self.bit = bit = self.nPayloadSize * 8 // h // w
        self.shape = h, w

        if bit == 8:
            # Mono or 8-bit Bayer
            img = np.array(self.data_buf).copy().reshape(*self.shape)
        elif bit == 24:
            # RGB image
            self.shape = (h, w, 3)
            img = np.array(self.data_buf).copy().reshape(*self.shape)
        elif bit == 16:
            raw = np.array(self.data_buf).copy().reshape(h, w, 2)
            img = raw[..., 1].astype(np.uint16) * 256 + raw[..., 0]
        elif bit == 12:
            self.shape = h, w
            arr = np.array(self.data_buf).copy().astype(np.uint16)
            arr2 = arr[1::3]
            arrl = (arr[::3] << 4) + ((arr2 & ~np.uint16(15)) >> 4)
            arrr = (arr[2::3] << 4) + (arr2 & np.uint16(15))
            img = np.concatenate([arrl[..., None], arrr[..., None]], 1).reshape(
                self.shape
            )
        else:
            raise ValueError(f"Unsupported bit depth: {bit}")

        return img

    def robust_get_frame(self) -> np.ndarray:
        """
        Returns a frame, with error recovery (mirrors HikCamera.robust_get_frame).
        """
        try:
            return self.get_frame()
        except StopIteration:
            raise
        except Exception as e:
            print(f"[MockHikCamera] Error in get_frame: {type(e).__name__}: {e}")
            # For mock, just retry once
            return self.get_frame()

    # ------------------------------------------------------------------
    # Convenience: demosaic raw frames to RGB
    # ------------------------------------------------------------------
    def demosaic(self, raw_frame: np.ndarray) -> np.ndarray:
        """
        Convert a raw Bayer frame to RGB using OpenCV demosaicing.

        Args:
            raw_frame: 2D uint8/uint16 array from get_frame().

        Returns:
            RGB uint8 array (h, w, 3).
        """
        if not self._is_bayer or self._demosaic_code is None:
            if raw_frame.ndim == 2:
                return cv2.cvtColor(raw_frame, cv2.COLOR_GRAY2RGB)
            return raw_frame

        return cv2.cvtColor(raw_frame, self._demosaic_code)

    def raw_to_uint8_rgb(self, raw, poww=1, demosaicing_method=None):
        """
        Simplified version of HikCamera.raw_to_uint8_rgb.
        Uses OpenCV demosaicing instead of process_raw.
        """
        rgb = self.demosaic(raw)
        if poww != 1 and raw.dtype == np.uint16:
            # Apply gamma / power correction for HDR raw
            maxval = float(2 ** self.bit - 1)
            rgb_f = rgb.astype(np.float32) / maxval
            rgb_f = np.power(rgb_f, poww)
            rgb = (rgb_f * 255).clip(0, 255).astype(np.uint8)
        return rgb

    # ------------------------------------------------------------------
    # Properties & helpers  (match HikCamera interface)
    # ------------------------------------------------------------------
    @property
    def ip(self) -> str:
        return self._ip

    @property
    def is_raw(self):
        return "Bayer" in self.__dict__.get("pixel_format", "RGB8")

    def get_shape(self) -> tuple:
        if self.shape is None:
            self.robust_get_frame()
        return self.shape

    @classmethod
    def get_all_ips(cls) -> list:
        return ["192.168.1.100"]

    @classmethod
    def get_cam(cls) -> "MockHikCamera":
        raise RuntimeError(
            "MockHikCamera.get_cam() requires a video_path. "
            "Use MockHikCamera(video_path) directly."
        )

    def save(self, img: np.ndarray, path: str = "") -> str:
        """Save an image to disk."""
        if self.is_raw:
            # For raw, save as PNG (lossless)
            path = path or f"/tmp/{self._ip}_raw.png"
            if img.ndim == 2:
                img = self.demosaic(img)
            cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        else:
            path = path or f"/tmp/{self._ip}.jpg"
            if img.ndim == 3 and img.shape[2] == 3:
                cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            else:
                cv2.imwrite(path, img)
        return path

    def get_bayer_pattern(self) -> str:
        """Return the Bayer pattern string (GBRG, GRBG, RGGB, BGGR)."""
        pf = self.pixel_format
        if "BayerGB" in pf:
            return "GBRG"
        elif "BayerGR" in pf:
            return "GRBG"
        elif "BayerRG" in pf:
            return "RGGB"
        elif "BayerBG" in pf:
            return "BGGR"
        raise NotImplementedError(f"No Bayer pattern for {pf}")

    # ------------------------------------------------------------------
    # No-op stubs (HikCamera compat)
    # ------------------------------------------------------------------
    def setting(self) -> None:
        """No-op (no hardware to configure)."""
        pass

    def set_rgb(self) -> None:
        self.pixel_format = "RGB8Packed"

    def set_raw(self, bit=12, packed=True) -> None:
        pass  # Already determined by file format

    def get_exposure(self) -> float:
        return 50000.0

    def set_exposure(self, t) -> None:
        pass

    def get_exposure_by_second(self) -> float:
        return 0.05

    def set_exposure_by_second(self, t) -> None:
        pass

    def adjust_auto_exposure(self, t=2) -> None:
        pass

    def continuous_adjust_exposure(self, interval=60) -> None:
        pass

    def set_OptimalPacketSize(self) -> None:
        pass

    def reset(self) -> None:
        """Reset playback to the beginning."""
        if self._is_raw_file and self._raw_file is not None:
            self._raw_file.seek(0)
        elif self._cap is not None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._frame_index = 0
        print("[MockHikCamera] Reset to frame 0")

    def _ping(self) -> bool:
        return True

    def waite(self, timeout: int = 20) -> None:
        pass

    def setitem(self, key: str, value: Any) -> None:
        """Store setting as attribute (no hardware call)."""
        pass

    def getitem(self, key: str) -> Any:
        """Return dummy values for known keys."""
        return 0

    def __getitem__(self, key):
        return self.getitem(key)

    def __setitem__(self, key, value):
        self.setitem(key, value)

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------
    @property
    def frame_index(self) -> int:
        return self._frame_index

    @property
    def total_frames(self) -> int:
        return self._total_frames

    def __repr__(self):
        return (
            f"MockHikCamera(video={os.path.basename(self.video_path)}, "
            f"ip={self._ip}, format={self.pixel_format}, "
            f"frames={self._total_frames}, open={self.is_open})"
        )
