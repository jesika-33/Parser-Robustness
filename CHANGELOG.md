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

### 4. Combined Scenarios (S4–S7), S5 Upload, S1 Re-sync & SROIE Reading-Order Fix (2026-12-13 Update)
- **`S1-Layout_Perturbation/make_perturbations.py`**
  - Re-applied our 3 fixes that were accidentally overwritten by web-upload commit `027d4bc` (optional `torch`/`piq`, `unified_metrics.py` hook, and `np.array_equal` check **before** `cv2.imwrite()`).
- **`S4-Layout-Visual/run_s4_layout_visual.py`, `S6-Glyph-Visual/run_s6_glyph_visual.py`, `S7-Glyph-Layout-Visual/run_s7_glyph_layout_visual.py`**
  - Added `../S2-Visual-Perturbation` to `sys.path` so `fsim_utils` and `visual_perturbations` import cleanly when run directly from their repository subfolders.
  - Updated hardcoded `"metric_implementation"` metadata string from `"PSNR uses max_p=4095"` to reflect the fixed 8-bit `max_p=255` PSNR/SSIM and signed-Scharr phase-congruency FSIM.
- **`S5-Glyph-Layout/` *(new)***
  - Added `run_s5_layout_on_glyph.py`, `compute_s5_fsim.py` (hooked to `unified_metrics.py` as default backend with `../S1-Layout_Perturbation` on `sys.path`), and complete `s5_overall_summary.csv` (all 18 cells, 2,949 images including all 347 SROIE medium line-compression images).
- **`evaluation/run_benchmark_v10.py` *(new)***
  - Added the PP-OCR / GLM-OCR evaluation runner and fixed `read_gt()` so **SROIE** is grouped into visual reading-order lines (`_lines_from_words`) when `GT_ORDER=reading` (previously SROIE ignored `GT_ORDER` and remained in raw `box/*.txt` annotation order).

---

## Remaining Open Items (Action Required)

1. **Unified image-metric recomputation (no OCR re-run needed):**
   - Run `python recompute_all_metrics.py` across existing S1–S7 outputs to replace the historical `max_p=4095` S2/S4/S6/S7 tables with unified 8-bit metrics.
2. **S7 Medium Line Compression (`n = 145`):**
   - Root cause verified: `S5_glyph_then_layout` and `S5_glyph_then_layout.zip` contain all 347 intact SROIE medium LC PNGs; the S7 run only received 7 files (with #7 `test_X51005230648_perturbed.png` truncated during extraction). Either re-run that single S7 slice from the full 347-image folder or document the truncated transfer in the report.
3. **Parser & report items:**
   - Re-run GLM-OCR S1–S3 without `PER_DATASET=100` (resumable from `preds_glmocr.jsonl` — only the remaining 247 SROIE images need inference).
   - Optionally rescore saved `preds_ppocr.jsonl` / `preds_glmocr.jsonl` with `SCORE_ONLY=1` using the fixed `evaluation/run_benchmark_v10.py` for SROIE reading-order parity with Tesseract.
   - Update report Tables 9–11 to unified 8-bit image metrics and reading-order S1–S3 OCR scores, remove undefined extra columns (`ΔBOW`, Tesseract `ΔRO*`/`Δτ*`/`Δcov`) per team guidelines, resolve broken `Table ??` refs and `[TEAM NOTE]` blocks, and fill Appendix B.4 Figs. 8–11.
