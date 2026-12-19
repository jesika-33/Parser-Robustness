# Benchmark for Parser Robustness to Visually Subtle Perturbations (DDA4220)

Source code, perturbation pipelines, unified image-similarity metrics, and evaluation runners for evaluating document-parser robustness (**Tesseract**, **PP-OCR**, and **GLM-OCR**) across 497 test documents from **CORD**, **SROIE**, and **FUNSD** under seven isolated and combined perturbation scenarios (**S1–S7**).

## Repository Structure

```text
Parser-Robustness/
├── S1-Layout_Perturbation/       # S1: Horizontal block displacement & vertical line compression
│   ├── make_perturbations.py
│   ├── README.md
│   └── data/
├── S2-Visual-Perturbation/       # S2: Gaussian blur, noise, contrast shift, JPEG + fast FSIM/SSIM/PSNR
│   ├── run_s2_perturbations.py
│   ├── visual_perturbations.py
│   ├── fast_fsim.py
│   ├── fsim_utils.py
│   └── README_perturbation.md
├── S3-Glyph_Perturbation/        # S3: Visually subtle homoglyph & diacritic substitutions
│   ├── perturbation.py
│   └── README.md
├── S4-Layout-Visual/             # S4: Combined Layout → Visual (+ metrics.csv, summary.csv, run_metadata.json)
│   └── run_s4_layout_visual.py
├── S5-Glyph-Layout/              # S5: Combined Glyph → Layout (+ s5_overall_summary.csv)
│   ├── run_s5_layout_on_glyph.py
│   └── compute_s5_fsim.py
├── S6-Glyph-Visual/              # S6: Combined Glyph → Visual (+ metrics.csv, summary.csv, run_metadata.json)
│   └── run_s6_glyph_visual.py
├── S7-Glyph-Layout-Visual/       # S7: Combined Glyph → Layout → Visual (+ metrics.csv, summary.csv, run_metadata.json)
│   └── run_s7_glyph_layout_visual.py
├── evaluation/                   # OCR evaluation & scoring runners (all 3 parsers)
│   ├── eval_tesseract_reading_v3.py   # Tesseract 5.5.4 (reading-order CER/WER evaluation)
│   └── run_benchmark_v10.py           # PP-OCRv5 & GLM-OCR evaluation across S1–S7
├── unified_metrics.py            # Shared 8-bit PSNR, SSIM, and Zhang et al. (2011) FSIM implementation
├── recompute_all_metrics.py      # Batch CLI for recomputing unified 8-bit image similarity metrics
└── CHANGELOG.md                  # Summary of pipeline & metric fixes
```

> **Note on top-level folders:** `S1`–`S7`, `unified_metrics.py`, and `recompute_all_metrics.py` remain at the repository root so relative imports across scenario scripts (`../S2-Visual-Perturbation`, `../S1-Layout_Perturbation`, and `unified_metrics`) resolve cleanly out of the box.

## Evaluation Runners (`evaluation/`)

- **Tesseract (`evaluation/eval_tesseract_reading_v3.py`):** Evaluates clean/perturbed image manifests against reading-order ground truth (see `S1-Layout_Perturbation/README.md` for full CLI flags and examples).
- **PP-OCR & GLM-OCR (`evaluation/run_benchmark_v10.py`):** Resumable batch runner for PP-OCRv5 and GLM-OCR across S1–S7 (configured via environment variables such as `PARSERS`, `SCENARIOS`, `GT_ORDER`, `PPOCR_MODEL`, and `GLM_MAX_SIDE`).
