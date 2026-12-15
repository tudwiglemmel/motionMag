

from __future__ import annotations

from typing import Tuple
import cv2
import cv2 as cv
import numpy as np

def transformRGB2YIQ(imgRGB: np.ndarray) -> np.ndarray:
    yiq_from_rgb = np.array([[0.299, 0.587, 0.114],
                             [0.59590059, -0.27455667, -0.32134392],
                             [0.21153661, -0.52273617, 0.31119955]])
    inShape=imgRGB.shape
    return np.dot(imgRGB.reshape(-1,3), yiq_from_rgb.transpose()).reshape(inShape)

def transformYIQ2RGB(imgYIQ: np.ndarray) -> np.ndarray:
    yiq_from_rgb = np.array([[0.299, 0.587, 0.114],
                             [0.59590059, -0.27455667, -0.32134392],
                             [0.21153661, -0.52273617, 0.31119955]])
    inShape=imgYIQ.shape
    return np.dot(imgYIQ.reshape(-1,3), np.linalg.inv(yiq_from_rgb).transpose()).reshape(inShape)

def read_video(path: str) -> Tuple[np.ndarray, float]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")

    frames = []
    fps = cap.get(cv.CAP_PROP_FPS) or 30.0

    ret = True
    while ret:
        ret, img = cap.read() # read one frame from the 'capture' object; img is (H, W, C)
        if ret:
            img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
            #scale to [0,1]
            img = img[:][:][:]/np.linalg.norm(img[:][:][:]).astype(np.float32)
            frames.append(img)
    video = np.stack(frames, axis=0) # dimensions (T, H, W, C)

    for frameidx in range(video.shape[0]):
        video[frameidx] = transformRGB2YIQ(video[frameidx])

    return video, fps

def write_video(
    video: np.ndarray, 
    path: str, 
    fps: float = 30.0
) -> None:
    """
    Writes a 4D NumPy array (frames, height, width, channels) to a video file.
    Expects float values in [0.0, 1.0] or uint8 values in [0, 255].
    """
    if video.ndim != 4:
        raise ValueError(f"Expected 4D array (frames, height, width, channels), got {video.ndim}D")

    num_frames, height, width, channels = video.shape

    for frameidx in range(video.shape[0]):
        video[frameidx] = transformYIQ2RGB(video[frameidx])

    out = cv.VideoWriter(path, cv.VideoWriter_fourcc(*'XVID'), 30, (video.shape[2], video.shape[1]))
    for i in range(video.shape[0]):
        data = video[i, :, :, :]
        data = cv.cvtColor(data, cv.COLOR_RGB2BGR)
        data = ((data - data.min()) * (1/(data.max() - data.min()) * 255)).astype('uint8')
        out.write(data)
    out.release()

# SLOP. REPLACE WITH HANDWRITTEN CODE.

# import time
# import cv2
# import numpy as np


# def record_webcam(
#     duration_seconds: float = 5.0,
#     camera_index: int = 0,
#     target_fps: float = 30.0,
#     width: int = 640,
#     height: int = 480,
# ) -> tuple[np.ndarray, float]:
#     """
#     Records raw, uncompressed video directly from a webcam into an in-memory 4D NumPy array.
#     Attempts to lock exposure and white balance to prevent artificial brightness flicker.

#     Returns:
#         tuple[np.ndarray, float]: (video_array of shape (F, H, W, 3) in [0.0, 1.0], actual_fps)
#     """
#     cap = cv2.VideoCapture(camera_index)
#     if not cap.isOpened():
#         raise RuntimeError(f"Could not open webcam at index {camera_index}")

#     try:
#         # 1. Request resolution and frame rate
#         cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
#         cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
#         cap.set(cv2.CAP_PROP_FPS, target_fps)

#         # 2. Warm up camera so auto-exposure/white-balance settle to lighting conditions
#         for _ in range(15):
#             cap.read()
#             time.sleep(0.03)

#         # 3. Lock Auto-Exposure and Auto-White-Balance
#         # Note: OpenCV backend flags vary by OS/driver (V4L2 on Linux, DSHOW/MSMF on Windows, AVFoundation on Mac).
#         # On V4L2/Linux: CAP_PROP_AUTO_EXPOSURE -> 1 means Manual/Locked, 3 means Auto.
#         # On Windows/Mac: 0 or 0.25 often disables it. We try the common standard flags safely:
#         cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
#         cap.set(cv2.CAP_PROP_AUTO_WB, 0)

#         # 4. Record frames directly into memory (no video codecs involved!)
#         frames: list[np.ndarray] = []
#         start_time = time.perf_counter()
#         end_time = start_time + duration_seconds

#         while time.perf_counter() < end_time:
#             ok, frame = cap.read()
#             if not ok:
#                 break
#             # Convert BGR from camera directly to RGB
#             rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             frames.append(rgb_frame)

#         total_time = time.perf_counter() - start_time

#     finally:
#         # Always release the camera hardware even if interrupted
#         cap.release()

#     if not frames:
#         raise RuntimeError("No frames were captured from the webcam.")

#     # 5. Calculate the *actual* captured FPS (webcams often drop frames or deviate from target_fps)
#     actual_fps = len(frames) / total_time

#     # 6. Stack into a 4D NumPy array normalized to [0.0, 1.0]
#     video_array = np.stack(frames, axis=0).astype(np.float32) / 255.0
#     return video_array, actual_fps