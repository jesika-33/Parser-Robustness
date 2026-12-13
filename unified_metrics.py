"""Unified 8-bit image similarity metrics (PSNR, SSIM, FSIM) for all benchmark scenarios (S1-S7).

Single source of truth imported by S1-Layout_Perturbation, S2-Visual-Perturbation,
S3-Glyph_Perturbation, and combined S4-S7 scripts to guarantee apples-to-apples
image-similarity comparisons across all scenarios:

- PSNR: Full resolution, standard 8-bit dynamic range (MAX_I = 255.0).
- SSIM: Standard 8-bit dynamic range (data_range = 255), isotropic cv2.INTER_AREA
  downsampling only when H * W > 400,000 pixels.
- FSIM: Zhang et al. (2011) log-Gabor phase congruency (T1=0.85, T2=160) with signed
  normalized Scharr gradient magnitude (CV_64F / 16.0), isotropic cv2.INTER_AREA
  downsampling only when H * W > 250,000 pixels.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
_S2_DIR = _REPO_ROOT / "S2-Visual-Perturbation"
if str(_S2_DIR) not in sys.path:
    sys.path.insert(0, str(_S2_DIR))

from fsim_utils import (  # noqa: E402
    FSIM_MAX_PIXELS,
    SSIM_MAX_PIXELS,
    compute_fsim,
    compute_psnr,
    compute_ssim,
    downsample_to_cap,
    make_fsim_scorer,
)

__all__ = [
    "SSIM_MAX_PIXELS",
    "FSIM_MAX_PIXELS",
    "downsample_to_cap",
    "compute_psnr",
    "compute_ssim",
    "compute_fsim",
    "make_fsim_scorer",
]
