#!/usr/bin/env python3

"""
Demo script for the HIK Camera Simulator.

Usage:
    # MockHikCamera (HikCamera SDK interface)
    python -m simulator.demo --video /path/to/video.raw

    # SimulatedPLCCamera (PLCCamera interface)
    python -m simulator.demo --video /path/to/video.raw --plc

    # Show frames with OpenCV window
    python -m simulator.demo --video /path/to/video.raw --show

    # Specify number of frames to grab
    python -m simulator.demo --video /path/to/video.raw -n 20
"""

import argparse
import time
import sys

import cv2
import numpy as np


def demo_mock_hik(video_path: str, num_frames: int, show: bool):
    """Demo the MockHikCamera (HikCamera-compatible interface)."""
    from simulator.mock_hik_camera import MockHikCamera

    print("=" * 60)
    print("MockHikCamera Demo")
    print("=" * 60)

    cam = MockHikCamera(video_path)
    print(f"Camera: {cam}")

    with cam:
        print(f"\nis_raw: {cam.is_raw}")
        print(f"pixel_format: {cam.pixel_format}")
        print(f"bit depth: {cam.bit}bpp")
        print(f"Total frames: {cam.total_frames}")
        print(f"\nGrabbing {num_frames} frames...\n")

        times = []
        for i in range(num_frames):
            t0 = time.time()
            img = cam.robust_get_frame()
            dt = time.time() - t0
            times.append(dt)

            # If raw bayer, demosaic for display
            if cam.is_raw and img.ndim == 2:
                display = cam.demosaic(img)
            else:
                display = img

            print(f"  Frame {i+1:3d}: shape={img.shape}, dtype={img.dtype}, "
                  f"min={img.min()}, max={img.max()}, time={dt*1000:.1f}ms")

            if show and display is not None:
                # Convert RGB to BGR for OpenCV display
                if display.ndim == 3 and display.shape[2] == 3:
                    bgr = cv2.cvtColor(display, cv2.COLOR_RGB2BGR)
                else:
                    bgr = display
                cv2.imshow("MockHikCamera", bgr)
                key = cv2.waitKey(1)
                if key == ord("q"):
                    break

        avg_ms = np.mean(times) * 1000
        fps = 1.0 / np.mean(times) if np.mean(times) > 0 else 0
        print(f"\nAverage: {avg_ms:.1f}ms/frame ({fps:.1f} fps)")

    if show:
        cv2.destroyAllWindows()


def demo_simulated_plc(video_path: str, num_frames: int, show: bool):
    """Demo the SimulatedPLCCamera (PLCCamera-compatible interface)."""
    from simulator.simulated_plc_camera import SimulatedPLCCamera

    print("\n" + "=" * 60)
    print("SimulatedPLCCamera Demo")
    print("=" * 60)

    settings = {
        "camera": {
            "industrial": {
                "video_path": video_path,
                "device_index": 0,
                "trigger_mode": "off",
            }
        }
    }

    cam = SimulatedPLCCamera(settings)
    cam.start()

    # Wait for first frame
    print("Waiting for first frame...")
    for _ in range(100):
        frame = cam.get_frame()
        if frame is not None:
            break
        time.sleep(0.05)

    if frame is None:
        print("ERROR: No frames received!")
        cam.stop()
        return

    w, h = cam.get_frame_size()
    print(f"Frame size: {w}x{h}")
    print(f"Devices: {cam.list_devices()}")
    print(f"\nGrabbing {num_frames} frames...\n")

    for i in range(num_frames):
        frame = cam.get_frame()
        if frame is not None:
            print(f"  Frame {i+1:3d}: shape={frame.shape}, dtype={frame.dtype}, "
                  f"min={frame.min()}, max={frame.max()}")

            if show:
                cv2.imshow("SimulatedPLCCamera", frame)
                key = cv2.waitKey(1)
                if key == ord("q"):
                    break
        time.sleep(1.0 / 30)  # ~30fps read rate

    cam.stop()

    if show:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="HIK Camera Simulator Demo")
    parser.add_argument("--video", required=True, help="Path to video or .raw file")
    parser.add_argument("-n", type=int, default=10, help="Number of frames to grab")
    parser.add_argument("--show", action="store_true", help="Show frames in OpenCV window")
    parser.add_argument("--plc", action="store_true", help="Also demo SimulatedPLCCamera")
    args = parser.parse_args()

    demo_mock_hik(args.video, args.n, args.show)

    if args.plc:
        demo_simulated_plc(args.video, args.n, args.show)


if __name__ == "__main__":
    main()
