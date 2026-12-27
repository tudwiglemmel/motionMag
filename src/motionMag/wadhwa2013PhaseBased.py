# phase based motion magnification approach based on wadhawa2013.
# code is adapted from https://github.com/brycedrennan/eulerian-magnification/blob/master/eulerian_magnification/motion.py

# Adapted from deep motion mag https://github.com/12dmodel/deep_motion_mag
# Copyright (c) 2016 Bryce Drennan
# Licensed under the MIT License (see NOTICE)

import functools
from collections.abc import Iterable, Iterator

import math
import cv2
import numpy as np
import scipy.fft

def wadhwa2013PhaseBased():
    '''
    Based on: https://people.csail.mit.edu/nwadhwa/phase-video/
    Adapted code provided by https://github.com/brycedrennan/eulerian-magnification/blob/master/eulerian_magnification/motion.py
    '''

    pass


#from eulerian_magnification.color import from_yiq, to_yiq
#from eulerian_magnification.filters import Bandpass
#from eulerian_magnification.pyramid import (build_laplacian,collapse_laplacian,default_levels,)

def default_levels(shape: tuple[int, ...], min_size: int = 16) -> int:
    """Deepest pyramid whose coarsest level is still at least `min_size` pixels."""
    return max(1, int(math.log2(min(shape[:2]) / min_size)) + 1)


def build_laplacian(image: np.ndarray, levels: int) -> list[np.ndarray]:
    """Band-pass levels, finest first, followed by the low-pass residual."""
    pyramid = []
    for _ in range(levels - 1):
        down = cv2.pyrDown(image)
        pyramid.append(image - cv2.pyrUp(down, dstsize=image.shape[1::-1]))
        image = down
    pyramid.append(image)
    return pyramid


def collapse_laplacian(pyramid: list[np.ndarray]) -> np.ndarray:
    image = pyramid[-1]
    for band in reversed(pyramid[:-1]):
        image = band + cv2.pyrUp(image, dstsize=band.shape[1::-1])
    return image

class Bandpass:
    """Streaming Butterworth band-pass filter over time.

    Call it with one frame (any array shape) at a time; it returns that frame's
    filtered value. State is two arrays per filter section, so memory does not
    grow with video length.
    """

    def __init__(self, fps: float, freq_min: float, freq_max: float, order: int = 1):
        if not 0 < freq_min < freq_max < fps / 2:
            raise ValueError(
                f"need 0 < freq_min < freq_max < fps/2 ({fps / 2:g} Hz), got {freq_min}-{freq_max} Hz"
            )
        sos = scipy.signal.butter(
            order, [freq_min, freq_max], btype="bandpass", fs=fps, output="sos"
        )
        self._sections = sos.tolist()  # python floats keep float32 frames float32
        self._zi = scipy.signal.sosfilt_zi(sos).tolist()
        self._state: list[list[np.ndarray]] = []

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if not self._state:
            # Start as if the first frame had always been there, so the output doesn't flash.
            self._state = [[z0 * x, z1 * x] for z0, z1 in self._zi]
        for (b0, b1, b2, _, a1, a2), z in zip(self._sections, self._state, strict=True):
            y = b0 * x + z[0]
            z[0] = b1 * x - a1 * y + z[1]
            z[1] = b2 * x - a2 * y
            x = y
        return x

_EPS = 1e-9


@functools.cache
def _riesz_kernels(shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Frequency responses of the Riesz transform: -i * w / |w|, per axis."""
    wy = scipy.fft.fftfreq(shape[0])[:, None]
    wx = scipy.fft.rfftfreq(shape[1])[None, :]
    norm = np.hypot(wx, wy)
    norm[0, 0] = 1
    return (-1j * wx / norm).astype(np.complex64), (-1j * wy / norm).astype(
        np.complex64
    )


def riesz(band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Riesz transform of a band-passed image (the 2-D analogue of the Hilbert transform)."""
    kx, ky = _riesz_kernels(band.shape)
    spectrum = scipy.fft.rfft2(band, workers=-1)
    return (
        scipy.fft.irfft2(spectrum * kx, s=band.shape, workers=-1),
        scipy.fft.irfft2(spectrum * ky, s=band.shape, workers=-1),
    )


class _Level:
    """Phase tracking state for one pyramid level."""

    def __init__(
        self, band: np.ndarray, fps: float, freq_min: float, freq_max: float, order: int
    ):
        self.prev = (band, *riesz(band))
        self.phase_cos = np.zeros_like(band)
        self.phase_sin = np.zeros_like(band)
        self.filter_cos = Bandpass(fps, freq_min, freq_max, order)
        self.filter_sin = Bandpass(fps, freq_min, freq_max, order)

    def magnify(
        self, band: np.ndarray, amplification: float, sigma: float
    ) -> np.ndarray:
        r, x, y = band, *riesz(band)
        pr, px, py = self.prev
        self.prev = (r, x, y)

        # Quaternion product current * conj(previous): the phase change since the last frame.
        q_r = r * pr + x * px + y * py
        q_x = pr * x - r * px
        q_y = pr * y - r * py
        q_xy = np.sqrt(q_x**2 + q_y**2) + _EPS
        q_amp = np.sqrt(q_r**2 + q_xy**2)
        dphase = np.arccos(np.clip(q_r / q_amp, -1, 1))
        self.phase_cos += dphase * q_x / q_xy
        self.phase_sin += dphase * q_y / q_xy

        # Band-pass the accumulated phase in time, then smooth it in space, trusting
        # strong edges (high amplitude) over flat noisy areas.
        amp = np.sqrt(q_amp)
        weight = cv2.GaussianBlur(amp, (0, 0), sigma) + _EPS
        pc = (
            cv2.GaussianBlur(self.filter_cos(self.phase_cos) * amp, (0, 0), sigma)
            / weight
        )
        ps = (
            cv2.GaussianBlur(self.filter_sin(self.phase_sin) * amp, (0, 0), sigma)
            / weight
        )

        # Shift the band's phase by the amplified phase.
        pc *= amplification
        ps *= amplification
        mag = np.sqrt(pc**2 + ps**2) + _EPS
        sin_over_mag = np.sin(mag) / mag
        return np.cos(mag) * r - sin_over_mag * (pc * x + ps * y)


def magnify_motion(
    frames: np.ndarray,
    fps: float,
    freq_min: float,
    freq_max: float,
    amplification: float = 20,
    *,
    levels: int | None = None,
    sigma: float = 2,
    order: int = 1,
) -> np.ndarray:

    #scale frames to 0 to 255 instead of 0 to 1
    for i in range(frames.shape[0]):
        data = frames[i, :, :, :]
        data = ((data - data.min()) * (1/(data.max() - data.min()) * 255)).astype('uint8')
        frames[i, :, :, :] = data
    
    """Amplify small motions by shifting local phase. uint8 BGR frames in and out.

    Only luminance is processed; color passes through untouched.
    """
    state: list[_Level] = []
    for frame in frames:
        yiq = frame
        levels = levels or default_levels(yiq.shape)
        bands = build_laplacian(np.ascontiguousarray(yiq[..., 0]), levels)
        if not state:
            state = [_Level(b, fps, freq_min, freq_max, order) for b in bands[:-1]]

        bands[:-1] = [
            s.magnify(b, amplification, sigma)
            for s, b in zip(state, bands[:-1], strict=True)
        ]
        #yiq[..., 0] = collapse_laplacian(bands)
        frames[frame[..., 0]] = collapse_laplacian(yiq)

    return frames
    