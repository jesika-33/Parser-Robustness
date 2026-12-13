# Changelog — Unified Metrics & Pipeline Bug Fixes

**Date:** 2026-12-13  
**Base Commit:** `0c4db8f` (`main`)

---

## Summary of Code Fixes

### 1. Fixed `+24.11 dB` PSNR & Saturated SSIM Bug (`S2-Visual-Perturbation/`)
- **`S2-Visual-Perturbation/fsim_utils.py`**
  - **PSNR:** Changed hardcoded `max_p = 4095.0` (12-bit satellite default from `image-similarity-measures`) to standard 8-bit **`255.0`**, eliminating the exact $+20\log_{10}(4095/255) = +24.1139\text{ dB}$ inflation across S2, S4, S6, and S7.
  - **SSIM:** Switched primary path to `skimage.metrics.structural_similarity(..., data_range=255)` with dynamic odd `win_size` clamping (safe on small Word-ROI crops); explicitly passes `max_p=255` when falling back to `image-similarity-measures` (fixing artificially saturated `0.9977–0.9999` SSIM scores under heavy noise/blur); added pure-OpenCV 8-bit fallback.
- **`S2-Visual-Perturbation/fast_fsim.py`**
  - Fixed `_scharr_gm()` from unsigned `cv2.CV_16U` (which clipped negative gradients to `0` and omitted `/ 16.0`) to signed normalized `cv2.Scharr(g, cv2.CV_64F, ...) / 16.0`, matching Zhang et al. (2011) with $T_2 = 160$.
  - Added inline Butterworth `_lowpassfilter()` fallback so `phasepack` is optional rather than a hard import failure.
- **`S2-Visual-Perturbation/run_s2_perturbations.py` & `README_perturbation.md`**
  - Updated startup log output and documentation to reflect unified 8-bit `data_range=255` PSNR/SSIM and signed normalized Scharr FSIM.

### 2. Upgraded to S1 Layout v2 (Paragraph-Normalized) & Fixed Orphan-File Bug (`S1-Layout_Perturbation/`)
- **`S1-Layout_Perturbation/make_perturbations.py`**
  - **Synced latest v2 S1 layout script:** Includes SROIE `box/*.txt` loading prior to `_find_json()`, local background estimation (`estimate_local_bg`) with dark-border guard, multi-column gutter-preserving line clustering (`_cluster_word_boxes_into_lines`), visual row grouping (`_group_lines_into_rows`), and paragraph-local midpoint-centered capped line compression (`perturb_line_compression`, fixing the CORD vs. FUNSD/SROIE cumulative page-drift discrepancy).
  - **Orphan skipped files:** Moved the `np.array_equal(gray, out_gray)` skip check **before** `cv2.imwrite()` so skipped unmodified images are never left on disk.
  - **Unified metrics & optional PyTorch:** Wired PSNR, SSIM, and FSIM to repo-wide `unified_metrics.py` (making `torch`/`piq` optional on CPU-only setups, with graceful fallback if run standalone).

### 3. Unified Image-Similarity Pipeline Across All Channels (`unified_metrics.py`, `S3-Glyph_Perturbation/`, `recompute_all_metrics.py`)
- **`unified_metrics.py` *(new)***: Single source of truth imported across S1, S2, S3 (and S4–S7):
  - **PSNR:** Full resolution, 8-bit `MAX_I = 255.0`.
  - **SSIM:** 8-bit `data_range = 255`, isotropic `cv2.INTER_AREA` downsampling only when $H \times W > 400{,}000$.
  - **FSIM:** Zhang et al. (2011) log-Gabor phase congruency + signed normalized Scharr (`CV_64F / 16.0`), isotropic `cv2.INTER_AREA` downsampling only when $H \times W > 250{,}000$.
- **`S3-Glyph_Perturbation/perturbation.py`**: Wired `compute_psnr`, `compute_ssim`, and `compute_fsim` to delegate to `unified_metrics.py` (replacing the non-standard 3-scale DoG/Sobel FSIM approximation whenever `unified_metrics` and OpenCV are available).
- **`recompute_all_metrics.py` *(new)***: Batch CLI to recompute unified 8-bit PSNR, SSIM, and FSIM (with per-group **mean ± SD** and **`pixel_identical`** pass-through flagging) from either a `--manifest` CSV or `--clean-dir` / `--perturbed-dir` folders, with `_normalize_stem()` supporting S3/S5/S6/S7 `test_<id>_perturbed.png` filenames.

---

## Remaining Open Items (Not Yet on `main` / Action Required)

1. **Uncommitted scripts to push to `main`:**
   - Combined-scenario generation scripts (**S4–S7**)
   - **PP-OCR**, **GLM-OCR**, and reading-order **Tesseract** evaluation/scoring scripts
2. **Runtime re-execution (no OCR re-run needed for metric fix):**
   - Smoke-test patched scripts in the ML Python environment (`numpy`, `opencv-python`, `scikit-image`, `scipy`).
   - Run `python recompute_all_metrics.py --clean-dir <clean> --perturbed-dir <out> --out-csv <metrics.csv> --summary-csv <summary.csv>` across existing S1–S7 outputs to regenerate Tables 10, 11 (including missing S5 SDs), and 25 on a unified 8-bit scale, and check `pixel_identical` counts on S5/S7 SROIE outputs (`S5 L2 LC n=486` vs. `S7 L2 LC n=145`).
3. **Pending parser & report items:**
   - Populate **Table 8** Tesseract reading-order clean baseline + GLM-OCR full-497 reading-order clean baseline (and capped clean CER).
   - Export missing GLM-OCR `S7 ΔBOW`, `S4–S6 ΔWER_cap`, `S4 ΔCER_med`, and dataset-stratified (CORD/FUNSD/SROIE) parser tables; optionally rescore Table 12 (S1–S3) in reading order.
   - Apply Overleaf report fixes: Table 9 PP-OCR SROIE/FUNSD column swap, Section 4.4.2 typo (`5.20/3.06` BD Blur L3), Table 6 right-margin overflow, broken `Table ??` refs, `DDA4220` → `DDA4020`, Figs. 8–11 placeholders, and remaining `[TEAM NOTE]` blocks.
