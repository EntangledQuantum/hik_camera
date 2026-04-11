#!/usr/bin/env python3

"""
Mock MvCameraControl_class — drop-in replacement for the Hikvision MVS SDK.

This module replicates the exact same symbols, ctypes structures, constants,
and MvCamera class that the real MVS SDK provides, but instead of talking to
camera hardware, it reads frames from a raw video file.

Usage:
    1. Set MVCAM_SDK_PATH to point to the directory containing this file.
    2. Set SIMCAM_VIDEO_PATH to your raw video file.
    3. Optionally set SIMCAM_IP (default 192.168.1.100) and SIMCAM_FPS.
    4. Run your existing code — it will discover and grab from the simulated camera.

Environment variables:
    SIMCAM_VIDEO_PATH   Path to raw camera dump (.raw) or video file (.mp4/.avi)
    SIMCAM_IP           Simulated camera IP (default: 192.168.1.100)
    SIMCAM_MODEL        Simulated camera model name (default: SimHikCamera)
    SIMCAM_FPS          Override playback FPS (default: from filename or 30)
    SIMCAM_LOOP         Loop video when exhausted (default: 1)

Raw file naming convention:
    Video_<timestamp>_w<WIDTH>_h<HEIGHT>_p<PixelFormat>_f<FPS>.raw
"""

import ctypes
from ctypes import Structure, Union, POINTER, c_uint, c_int, c_ubyte, c_char, c_uint32
import os
import re
import time
import threading

import cv2
import numpy as np


# ============================================================================
# Constants  (same values as the real SDK)
# ============================================================================

MV_GIGE_DEVICE = 0x00000001
MV_USB_DEVICE = 0x00000004
MV_ACCESS_Exclusive = 1
MV_TRIGGER_MODE_ON = 0
MV_TRIGGER_MODE_OFF = 1
MV_TRIGGER_SOURCE_SOFTWARE = 7

MV_OK = 0x00000000
MV_E_HANDLE = 0x80000000
MV_E_RESOURCE = 0x80000002

# Pixel format codes
PIXEL_FORMAT_Mono8 = 0x01080001
PIXEL_FORMAT_BayerGR8 = 0x01080008
PIXEL_FORMAT_BayerRG8 = 0x01080009
PIXEL_FORMAT_BayerGB8 = 0x0108000A
PIXEL_FORMAT_BayerBG8 = 0x0108000B
PIXEL_FORMAT_RGB8 = 0x02180014
PIXEL_FORMAT_BGR8 = 0x02180015

_PIXEL_FORMAT_NAME_TO_CODE = {
    "Mono8": PIXEL_FORMAT_Mono8,
    "BayerGR8": PIXEL_FORMAT_BayerGR8,
    "BayerRG8": PIXEL_FORMAT_BayerRG8,
    "BayerGB8": PIXEL_FORMAT_BayerGB8,
    "BayerBG8": PIXEL_FORMAT_BayerBG8,
    "RGB8": PIXEL_FORMAT_RGB8,
    "BGR8": PIXEL_FORMAT_BGR8,
    "RGB8Packed": PIXEL_FORMAT_RGB8,
}

# Bytes per pixel for each format
_PIXEL_FORMAT_BPP = {
    "Mono8": 1,
    "BayerGR8": 1,
    "BayerRG8": 1,
    "BayerGB8": 1,
    "BayerBG8": 1,
    "RGB8": 3,
    "BGR8": 3,
    "RGB8Packed": 3,
}


# ============================================================================
# ctypes Structures  (matching the real SDK's layout)
# ============================================================================

class MV_GIGE_DEVICE_INFO(Structure):
    """GigE device info — matches the real SDK struct accessed by plc_camera.py.

    Uses c_ubyte for char arrays so that iteration yields ints,
    matching plc_camera.py's `chr(c) for c in chModelName if c` pattern.
    """
    _fields_ = [
        ("nIpCfgOption", c_uint),
        ("nIpCfgCurrent", c_uint),
        ("nCurrentIp", c_uint),
        ("nCurrentSubNetMask", c_uint),
        ("nDefultGateWay", c_uint),
        ("chManufacturerName", c_ubyte * 32),
        ("chModelName", c_ubyte * 32),
        ("chDeviceVersion", c_ubyte * 32),
        ("chManufacturerSpecificInfo", c_ubyte * 48),
        ("chSerialNumber", c_ubyte * 16),
        ("chUserDefinedName", c_ubyte * 16),
        ("nNetExport", c_uint),
        ("nReserved", c_uint * 4),
    ]


class MV_USB3_DEVICE_INFO(Structure):
    """USB3 device info — matches the real SDK struct."""
    _fields_ = [
        ("CrtUrl", c_ubyte * 256),
        ("chVendorName", c_ubyte * 64),
        ("chModelName", c_ubyte * 64),
        ("chFamilyName", c_ubyte * 64),
        ("chDeviceVersion", c_ubyte * 64),
        ("chManufacturerName", c_ubyte * 64),
        ("chSerialNumber", c_ubyte * 64),
        ("chUserDefinedName", c_ubyte * 64),
        ("nbcdUSB", c_uint),
        ("nDeviceAddress", c_uint),
        ("nReserved", c_uint * 2),
    ]


class _SpecialInfo(Union):
    """Union of GigE and USB3 device info."""
    _fields_ = [
        ("stGigEInfo", MV_GIGE_DEVICE_INFO),
        ("stUsb3VInfo", MV_USB3_DEVICE_INFO),
    ]


class MV_CC_DEVICE_INFO(Structure):
    """Device info structure — accessed via ctypes.cast(POINTER(...)).contents."""
    _fields_ = [
        ("nMajorVer", c_uint),
        ("nMinorVer", c_uint),
        ("nMacAddrHigh", c_uint),
        ("nMacAddrLow", c_uint),
        ("nTLayerType", c_uint),
        ("nReserved", c_uint * 4),
        ("SpecialInfo", _SpecialInfo),
    ]


class MV_CC_DEVICE_INFO_LIST(Structure):
    """Device info list — populated by MV_CC_EnumDevices."""
    _fields_ = [
        ("nDeviceNum", c_uint),
        ("pDeviceInfo", POINTER(MV_CC_DEVICE_INFO) * 256),
    ]


class MV_FRAME_INFO(Structure):
    """Frame info structure — stFrameInfo inside MV_FRAME_OUT."""
    _fields_ = [
        ("nWidth", c_uint),
        ("nHeight", c_uint),
        ("enPixelType", c_uint),
        ("nFrameNum", c_uint),
        ("nDevTimeStampHigh", c_uint),
        ("nDevTimeStampLow", c_uint),
        ("nReserved0", c_uint),
        ("nHostTimeStamp", ctypes.c_int64),
        ("nFrameLen", c_uint),
        ("nSecondCount", c_uint),
        ("nMilliSecond", c_uint),
        ("nMicroSecond", c_uint),
        ("nLostPacket", c_uint),
        ("nUnparsedChunkNum", c_uint),
        ("nReserved", c_uint * 36),
    ]


# For compatibility, alias
MV_FRAME_OUT_INFO_EX = MV_FRAME_INFO


class MVCC_INTVALUE(Structure):
    """Integer value structure used by MV_CC_GetIntValue."""
    _fields_ = [
        ("nCurValue", c_uint),
        ("nMax", c_uint),
        ("nMin", c_uint),
        ("nInc", c_uint),
        ("nReserved", c_uint * 4),
    ]


class MVCC_FLOATVALUE(Structure):
    """Float value structure used by MV_CC_GetFloatValue.

    Matches the real SDK's MVCC_FLOATVALUE so that plc_camera.py can
    read GenICam float nodes (ResultingFrameRate, AcquisitionFrameRate, etc.).
    """
    _fields_ = [
        ("fCurValue", ctypes.c_float),
        ("fMax", ctypes.c_float),
        ("fMin", ctypes.c_float),
        ("nReserved", c_uint * 4),
    ]


class MV_FRAME_OUT(Structure):
    """Frame output structure — passed to MV_CC_GetImageBuffer."""
    _fields_ = [
        ("pBufAddr", POINTER(c_ubyte)),
        ("stFrameInfo", MV_FRAME_INFO),
    ]


# ============================================================================
# Raw file parser
# ============================================================================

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


def _ip_str_to_int(ip: str) -> int:
    """Convert IP string '192.168.1.100' → 32-bit integer."""
    parts = [int(p) for p in ip.split(".")]
    return (parts[0] << 24) | (parts[1] << 16) | (parts[2] << 8) | parts[3]


# ============================================================================
# Shared simulated camera state
# ============================================================================

class _SimCameraState:
    """
    Holds the global state for the simulated camera.

    A single simulated camera is created from environment variables.
    All MvCamera instances share this state (matching real SDK behaviour
    where there's one physical camera).
    """

    def __init__(self):
        self.video_path = os.environ.get("SIMCAM_VIDEO_PATH", "")
        self.ip_str = os.environ.get("SIMCAM_IP", "192.168.1.100")
        self.model_name = os.environ.get("SIMCAM_MODEL", "SimHikCamera")
        self.loop = os.environ.get("SIMCAM_LOOP", "1") == "1"

        self.ip_int = _ip_str_to_int(self.ip_str)

        # Determine source type and metadata
        self.is_raw_file = self.video_path.lower().endswith(".raw") if self.video_path else False
        self.width = 0
        self.height = 0
        self.pixel_format_name = "BayerGB8"
        self.pixel_format_code = PIXEL_FORMAT_BayerGB8
        self.bytes_per_pixel = 1
        self.frame_byte_size = 0
        self.fps = 30.0

        if self.video_path and os.path.isfile(self.video_path):
            if self.is_raw_file:
                meta = _parse_raw_filename(self.video_path)
                self.width = meta["width"]
                self.height = meta["height"]
                self.pixel_format_name = meta["pixel_format"]
                self.pixel_format_code = _PIXEL_FORMAT_NAME_TO_CODE.get(
                    self.pixel_format_name, PIXEL_FORMAT_BayerGB8
                )
                self.bytes_per_pixel = _PIXEL_FORMAT_BPP.get(
                    self.pixel_format_name, 1
                )
                self.frame_byte_size = self.width * self.height * self.bytes_per_pixel
                self.fps = float(meta["fps"]) if meta["fps"] else 30.0
            else:
                # Standard video file — probe with OpenCV
                cap = cv2.VideoCapture(self.video_path)
                if cap.isOpened():
                    self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    self.pixel_format_name = "BGR8"
                    self.pixel_format_code = PIXEL_FORMAT_BGR8
                    self.bytes_per_pixel = 3
                    self.frame_byte_size = self.width * self.height * 3
                    cap.release()

        fps_override = os.environ.get("SIMCAM_FPS")
        if fps_override:
            self.fps = float(fps_override)

        # Build the fake device info for enumeration
        self.dev_info = MV_CC_DEVICE_INFO()
        self.dev_info.nTLayerType = MV_GIGE_DEVICE
        self.dev_info.SpecialInfo.stGigEInfo.nCurrentIp = self.ip_int
        # Set model name into c_ubyte array (so chr(c) iteration works)
        model_bytes = self.model_name.encode("ascii")[:31]
        for i, b in enumerate(model_bytes):
            self.dev_info.SpecialInfo.stGigEInfo.chModelName[i] = b

        if self.video_path:
            print(f"[SimCam] Initialized: {os.path.basename(self.video_path)}, "
                  f"{self.width}x{self.height}, {self.pixel_format_name}, "
                  f"{self.fps}fps, ip={self.ip_str}")
        else:
            print("[SimCam] WARNING: SIMCAM_VIDEO_PATH not set, no video source!")


# Create the global state once at import time
_sim_state = _SimCameraState()


# ============================================================================
# MvCamera class  (the core mock)
# ============================================================================

class MvCamera:
    """
    Mock MvCamera — replaces the real Hikvision MvCamera class.

    Provides all the methods that plc_camera.py calls, reading frames
    from the configured video source instead of real hardware.
    """

    def __init__(self):
        self._dev_info = None
        self._is_open = False
        self._is_grabbing = False
        self._file_handle = None
        self._video_cap = None
        self._pixel_format_code = _sim_state.pixel_format_code
        self._frame_buf = None
        self._frame_count = 0
        self._last_frame_time = 0.0
        self._lock = threading.Lock()

    # ── Static / class methods ────────────────────────────────────

    @staticmethod
    def MV_CC_EnumDevices(tl_type, device_list):
        """
        Enumerate devices — populates device_list with our simulated camera.

        plc_camera.py calls:
            ret = MvCamera.MV_CC_EnumDevices(tl_type, device_list)
        """
        if not _sim_state.video_path or not os.path.isfile(_sim_state.video_path):
            device_list.nDeviceNum = 0
            print("[SimCam] EnumDevices: no video source, returning 0 devices")
            return MV_OK

        # Expose one simulated GigE device
        device_list.nDeviceNum = 1
        device_list.pDeviceInfo[0] = ctypes.pointer(_sim_state.dev_info)

        print(f"[SimCam] EnumDevices: found 1 simulated device (ip={_sim_state.ip_str})")
        return MV_OK

    # ── Instance methods (called on self._cam in plc_camera.py) ──

    def MV_CC_CreateHandle(self, dev_info):
        """
        Create a handle to the camera device.

        plc_camera.py calls:
            ret = self._cam.MV_CC_CreateHandle(dev_info)
        """
        self._dev_info = dev_info
        print("[SimCam] CreateHandle: OK")
        return MV_OK

    def MV_CC_OpenDevice(self, access_mode=MV_ACCESS_Exclusive, switch_key=0):
        """
        Open the device — opens the video source file.

        plc_camera.py calls:
            ret = self._cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        """
        if self._is_open:
            return MV_OK

        video_path = _sim_state.video_path
        if not video_path or not os.path.isfile(video_path):
            print("[SimCam] OpenDevice: FAIL — no video file")
            return MV_E_RESOURCE

        if _sim_state.is_raw_file:
            self._file_handle = open(video_path, "rb")
            # Pre-allocate the ctypes buffer
            self._frame_buf = (c_ubyte * _sim_state.frame_byte_size)()
        else:
            self._video_cap = cv2.VideoCapture(video_path)
            if not self._video_cap.isOpened():
                print(f"[SimCam] OpenDevice: FAIL — cannot open {video_path}")
                return MV_E_RESOURCE
            buf_size = _sim_state.width * _sim_state.height * 3
            self._frame_buf = (c_ubyte * buf_size)()

        self._is_open = True
        self._frame_count = 0
        print(f"[SimCam] OpenDevice: OK ({os.path.basename(video_path)})")
        return MV_OK

    def MV_CC_GetOptimalPacketSize(self):
        """
        Return a typical GigE jumbo frame packet size.

        plc_camera.py calls:
            pkt_size = self._cam.MV_CC_GetOptimalPacketSize()
        """
        return 8164

    def MV_CC_SetIntValue(self, key, value):
        """No-op — setting integer values on simulated camera."""
        return MV_OK

    def MV_CC_SetEnumValue(self, key, value):
        """
        Handle pixel format changes (store for frame generation).

        plc_camera.py calls:
            ret = self._cam.MV_CC_SetEnumValue("PixelFormat", self.pixel_format_value)
            ret = self._cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
        """
        if key == "PixelFormat":
            self._pixel_format_code = value
            print(f"[SimCam] SetEnumValue: PixelFormat=0x{value:08X}")
        return MV_OK

    def MV_CC_SetEnumValueByString(self, key, value):
        """No-op — setting enum values by string."""
        return MV_OK

    def MV_CC_SetBoolValue(self, key, value):
        """No-op."""
        return MV_OK

    def MV_CC_SetFloatValue(self, key, value):
        """No-op."""
        return MV_OK

    def MV_CC_SetStringValue(self, key, value):
        """No-op."""
        return MV_OK

    def MV_CC_SetCommandValue(self, key):
        """No-op."""
        return MV_OK

    def MV_CC_GetIntValue(self, key, stParam):
        """
        Get integer value stub — used by HikCamera for PayloadSize.

        stParam is MVCC_INTVALUE, we set nCurValue.
        """
        if key == "PayloadSize":
            stParam.nCurValue = _sim_state.frame_byte_size
        return MV_OK

    def MV_CC_GetBoolValue(self, key, value):
        """No-op."""
        return MV_OK

    def MV_CC_GetEnumValue(self, key, value):
        """No-op."""
        return MV_OK

    def MV_CC_GetFloatValue(self, key, value):
        """Return simulated float GenICam values.

        Populates the MVCC_FLOATVALUE struct for keys that plc_camera.py
        queries: ResultingFrameRate and AcquisitionFrameRate.
        """
        if key in ("ResultingFrameRate", "AcquisitionFrameRate"):
            value.fCurValue = _sim_state.fps
            value.fMax = 500.0
            value.fMin = 1.0
        return MV_OK

    def MV_CC_GetStringValue(self, key, value):
        """No-op."""
        return MV_OK

    def MV_CC_StartGrabbing(self):
        """
        Start grabbing frames.

        plc_camera.py calls:
            ret = self._cam.MV_CC_StartGrabbing()
        """
        self._is_grabbing = True
        self._last_frame_time = 0.0
        print("[SimCam] StartGrabbing: OK")
        return MV_OK

    def MV_CC_GetImageBuffer(self, out_frame, timeout_ms):
        """
        Get the next frame into out_frame.

        plc_camera.py calls:
            ret = self._cam.MV_CC_GetImageBuffer(out_frame, 1000)

        This is the critical method — reads the next frame from the video
        source and populates the MV_FRAME_OUT structure exactly as the
        real SDK would.
        """
        if not self._is_grabbing:
            return MV_E_HANDLE

        # FPS throttle
        now = time.time()
        min_interval = 1.0 / _sim_state.fps
        elapsed = now - self._last_frame_time
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)

        frame_data = None
        w = _sim_state.width
        h = _sim_state.height

        if _sim_state.is_raw_file:
            frame_data = self._read_raw_frame()
        else:
            frame_data = self._read_video_frame()

        if frame_data is None:
            return MV_E_RESOURCE

        buf_size = len(frame_data)

        # Copy frame data into our persistent buffer
        ctypes.memmove(self._frame_buf, frame_data, buf_size)

        # Populate MV_FRAME_OUT
        out_frame.pBufAddr = ctypes.cast(self._frame_buf, POINTER(c_ubyte))
        out_frame.stFrameInfo.nWidth = w
        out_frame.stFrameInfo.nHeight = h
        out_frame.stFrameInfo.nFrameLen = buf_size
        out_frame.stFrameInfo.enPixelType = self._pixel_format_code
        out_frame.stFrameInfo.nFrameNum = self._frame_count

        self._frame_count += 1
        self._last_frame_time = time.time()

        return MV_OK

    def _read_raw_frame(self):
        """Read one raw frame from the .raw file."""
        expected = _sim_state.frame_byte_size
        data = self._file_handle.read(expected)
        if len(data) < expected:
            if _sim_state.loop:
                self._file_handle.seek(0)
                data = self._file_handle.read(expected)
                if len(data) < expected:
                    return None
                print("[SimCam] Video looped back to start")
            else:
                return None
        return data

    def _read_video_frame(self):
        """Read one frame from a standard video file."""
        ret, frame = self._video_cap.read()
        if not ret:
            if _sim_state.loop:
                self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self._video_cap.read()
                if not ret:
                    return None
                print("[SimCam] Video looped back to start")
            else:
                return None
        # Return raw bytes — for BGR8 pixel format, OpenCV gives BGR directly
        return frame.flatten().tobytes()

    def MV_CC_FreeImageBuffer(self, out_frame):
        """
        Free the image buffer — no-op for mock since we reuse the buffer.

        plc_camera.py calls:
            self._cam.MV_CC_FreeImageBuffer(out_frame)
        """
        return MV_OK

    def MV_CC_StopGrabbing(self):
        """Stop grabbing frames."""
        self._is_grabbing = False
        print("[SimCam] StopGrabbing: OK")
        return MV_OK

    def MV_CC_CloseDevice(self):
        """Close the device — release video resources."""
        if self._file_handle is not None:
            self._file_handle.close()
            self._file_handle = None
        if self._video_cap is not None:
            self._video_cap.release()
            self._video_cap = None
        self._is_open = False
        print("[SimCam] CloseDevice: OK")
        return MV_OK

    def MV_CC_DestroyHandle(self):
        """Destroy the camera handle — cleanup."""
        if self._is_open:
            self.MV_CC_CloseDevice()
        return MV_OK

    def MV_CC_GetOneFrameTimeout(self, buf_ref, buf_size, frame_info, timeout):
        """
        Alternative frame grab method used by HikCamera._get_one_frame_to_buf.

        Fills buf_ref (a ctypes byref) and frame_info with frame data.
        """
        if not self._is_grabbing:
            return MV_E_HANDLE

        # FPS throttle
        now = time.time()
        min_interval = 1.0 / _sim_state.fps
        elapsed = now - self._last_frame_time
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)

        if _sim_state.is_raw_file:
            frame_data = self._read_raw_frame()
        else:
            frame_data = self._read_video_frame()

        if frame_data is None:
            return MV_E_RESOURCE

        # Copy into the buffer
        ctypes.memmove(buf_ref, frame_data, len(frame_data))

        # Update frame info
        frame_info.nWidth = _sim_state.width
        frame_info.nHeight = _sim_state.height
        frame_info.nFrameLen = len(frame_data)
        frame_info.enPixelType = self._pixel_format_code
        frame_info.nFrameNum = self._frame_count

        self._frame_count += 1
        self._last_frame_time = time.time()

        return MV_OK
