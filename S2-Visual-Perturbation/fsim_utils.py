"""PSNR / SSIM / FSIM helpers with documented caps for large images.

Budget note: full-res phase-congruency FSIM and skimage SSIM on ~34 MP
receipts take minutes per pair; 5,964 pairs cannot finish under one hour.
PSNR is cheap → always full resolution.

Policy (README_perturbation.md):
  - PSNR: full resolution, standard 8-bit dynamic range (MAX_I = 255.0)
  - SSIM: standard 8-bit dynamic range (data_range = 255); full res if
    pixels <= SSIM_MAX_PIXELS, else isotropic downsample (cv2.INTER_AREA)
  - FSIM: fast_fsim (Zhang et al. 2011 log-Gabor PC + signed normalized Scharr);
    inputs capped to FSIM_MAX_PIXELS (cv2.INTER_AREA); NaN + warning on failure
"""

from __future__ import annotations

import warnings

import cv2
import numpy as np

from fast_fsim import FSIMCache, fsim_gray

SSIM_MAX_PIXELS = 400_000
FSIM_MAX_PIXELS = 250_000

_ISM_OK = True
_ISM_ERR = ""
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from image_similarity_measures.quality_metrics import (
            psnr as _ism_psnr,
            ssim as _ism_ssim,
        )
except Exception as e:  # pragma: no cover
    _ISM_OK = False
    _ISM_ERR = str(e)

try:
    from skimage.metrics import peak_signal_noise_ratio as _sk_psnr
    from skimage.metrics import structural_similarity as _sk_ssim
except Exception:  # pragma: no cover
    _sk_psnr = None
    _sk_ssim = None


def ism_available() -> bool:
    return _ISM_OK


def ism_error() -> str:
    return _ISM_ERR


def _n_pixels(img: np.ndarray) -> int:
    return int(img.shape[0]) * int(img.shape[1])


def downsample_to_cap(img: np.ndarray, max_pixels: int) -> np.ndarray:
    n = _n_pixels(img)
    if n <= max_pixels:
        return img
    scale = (max_pixels / n) ** 0.5
    new_w = max(1, int(round(img.shape[1] * scale)))
    new_h = max(1, int(round(img.shape[0] * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (new_w, new_h), interpolation=interp)


def to_gray_u8(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:, :, 0]
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported shape {img.shape}")


def to_rgb_u8(img: np.ndarray) -> np.ndarray:
    """BGR/gray uint8 → RGB uint8 HxWx3 for metric libraries."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.ndim == 3 and img.shape[2] == 1:
        return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    raise ValueError(f"Unsupported shape {img.shape}")


def _ssim_opencv_u8(a_rgb: np.ndarray, b_rgb: np.ndarray) -> float:
    """Pure OpenCV/NumPy 8-bit Gaussian-windowed SSIM fallback (data_range=255)."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    vals = []
    for ch in range(a_rgb.shape[2]):
        x = a_rgb[:, :, ch].astype(np.float32)
        y = b_rgb[:, :, ch].astype(np.float32)
        mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
        mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x2 = np.maximum(0.0, cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2)
        sigma_y2 = np.maximum(0.0, cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2)
        sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy
        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        vals.append(float(np.mean(num / np.maximum(den, 1e-8))))
    return float(np.mean(vals))


def compute_psnr(clean: np.ndarray, pert: np.ndarray) -> float:
    """Compute full-resolution 8-bit PSNR (MAX_I = 255.0)."""
    a = to_rgb_u8(clean)
    b = to_rgb_u8(pert)
    if a.shape != b.shape:
        return float("nan")
    d = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(d * d))
    if mse == 0.0:
        return float("inf")
    return float(20.0 * np.log10(255.0 / np.sqrt(mse)))


def compute_ssim(clean: np.ndarray, pert: np.ndarray) -> float:
    """Compute 8-bit SSIM (data_range=255) with isotropic pixel cap."""
    try:
        a = to_rgb_u8(clean)
        b = to_rgb_u8(pert)
        if a.shape != b.shape:
            return float("nan")
        if _n_pixels(a) > SSIM_MAX_PIXELS:
            a = downsample_to_cap(a, SSIM_MAX_PIXELS)
            b = downsample_to_cap(b, SSIM_MAX_PIXELS)
            if a.shape != b.shape:
                b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
        min_side = min(a.shape[0], a.shape[1])
        if _sk_ssim is not None and min_side >= 3:
            win_size = min(7, min_side if min_side % 2 == 1 else min_side - 1)
            return float(_sk_ssim(a, b, win_size=win_size, channel_axis=2, data_range=255))
        if _ISM_OK and min_side >= 11:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # Explicitly pass max_p=255 (ISM defaults to 12-bit max_p=4095!)
                return float(_ism_ssim(a, b, max_p=255))
        return _ssim_opencv_u8(a, b)
    except Exception:
        return float("nan")


def make_fsim_scorer(clean: np.ndarray):
    """Return callable pred -> FSIM, with clean PC/GM cached. Caps resolution."""
    g = to_gray_u8(clean)
    g = downsample_to_cap(g, FSIM_MAX_PIXELS)
    # FSIMCache expects arrays it can convert; pass gray via RGB-compatible path
    cache = FSIMCache(g[:, :, None] if g.ndim == 2 else g)

    def score(pred: np.ndarray) -> float:
        try:
            p = to_gray_u8(pred)
            p = downsample_to_cap(p, FSIM_MAX_PIXELS)
            if p.shape != g.shape:
                p = cv2.resize(p, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
            return cache.compute(p)
        except Exception as e:
            warnings.warn(f"FSIM failed, writing NaN: {e}", stacklevel=2)
            return float("nan")

    return score


def compute_fsim(clean: np.ndarray, pert: np.ndarray) -> float:
    return make_fsim_scorer(clean)(pert)
