# S1 — Layout Perturbation Benchmark

A reproducible benchmark for measuring how visually subtle, image-space layout perturbations affect OCR transcription accuracy and reading order on document images.

## Overview

The pipeline is split into two independent command-line stages:

1. **`make_perturbations.py`** applies image-space layout perturbations (`block_displacement` and `line_compression`), computes image-similarity metrics (`PSNR`, `SSIM`, and optionally `FSIM`), and writes `manifest.csv`, `skipped.csv`, and `summary.csv`.
2. **`../evaluation/eval_tesseract_reading_v3.py`** reads `manifest.csv`, runs Tesseract OCR on each clean/perturbed pair, and computes transcription metrics (`CER`, `WER`, order-insensitive `BoW F1`) alongside reading-order metrics (`RO-ED`, `Kendall's τ`, `LCS ratio`, line `coverage`, and survivorship-bias-free common-subset deltas).

The two stages are decoupled: you can regenerate perturbations without rerunning OCR, or re-evaluate an existing manifest under different Tesseract settings (`--psm`, `--oem`) or grouping ablations (`--no-group-entities`).

## Project Data Layout

The scripts expect datasets under a root directory (for example `data/`) following these layouts:

```text
data/
├── CORD/
│   └── test/
│       ├── image/
│       │   └── *.png
│       └── json/
│           └── *.json
│
├── FUNSD/
│   └── testing_data/
│       ├── images/
│       │   └── *.png
│       └── annotations/
│           └── *.json
│
└── SROIE/
    └── test/
        ├── img/          # images/ is also accepted
        │   └── *.jpg
        └── box/          # boxes/ is also accepted
            └── *.txt
```

Each image must have a corresponding annotation/ground-truth file sharing the same filename stem (e.g., `image/receipt_001.png` ↔ `json/receipt_001.json`). Both scripts include fallback path discovery (and `eval_tesseract_reading_v3.py` also honors an optional `gt_path` column if present in the manifest), but the structures above are the expected defaults.

## Perturbations (`make_perturbations.py`)

Two image-space layout perturbations are applied with identical relative strengths across all datasets. Original image dimensions are always preserved (no padding), keeping image-similarity metrics directly comparable.

| Perturbation | Description | Strengths |
| --- | --- | --- |
| `block_displacement` | Selects one text region per image and shifts it horizontally by up to `strength × image_width`, choosing the direction (left or right) with more space and clamping to the available room. The chosen region is frozen across strengths for each image so similarity metrics degrade monotonically. | `0.01`, `0.02`, `0.03` |
| `line_compression` | Groups horizontally aligned segments into visual rows, splits rows into local paragraphs at large vertical gaps (`> 1.8 × median_line_height`), and compresses inter-line gaps within each paragraph by `strength`. Compression is centered on each paragraph's midpoint and capped per line at `max(1.0, strength × 2.0 × median_line_height)` to prevent unbounded page drift on tall forms. | `0.02`, `0.05`, `0.10` |

### Region Sources & Background Fill

- **`--regions`** controls how text regions and lines are obtained:
  - `auto` *(default)*: use dataset annotations when available, otherwise fall back to image-based heuristics.
  - `annotations`: require annotations; images without usable annotations are skipped.
  - `heuristics`: detect lines and regions from the image via Otsu thresholding, morphology, and adaptive row projections.
- **Supported annotation formats in `make_perturbations.py`:**
  - **CORD:** word quadrilaterals in `valid_line` define line boxes; `group_id` / `sub_group_id` define grouped block regions.
  - **FUNSD:** `form` boxes provide block regions; word boxes are clustered into line segments while splitting across wide horizontal gutters to avoid erasing table ruling lines.
  - **SROIE:** quadrilateral coordinates in `box/*.txt` (or `boxes/*.txt`) provide line boxes.
- **`--bg-strategy`** controls the fallback global background estimate (while moved boxes are erased using a local 4 px non-ink ring around each box):
  - `border` *(default)*: per-channel mode of a 2 px border ring around the image, automatically falling back to the non-ink median if a dark scanner border surrounds a light page.
  - `nonink`: median of all pixels classified as non-ink by Otsu thresholding.

## Requirements

- **Python 3.10+**
- **Tesseract OCR** available on `PATH`, plus a `tessdata` directory containing the trained data for `--lang` (default `eng`).
- **Python packages for perturbation generation (`make_perturbations.py`):**
  - Required: `numpy`, `opencv-python`
  - Similarity metrics: prefers the repository's shared `unified_metrics.py` (in the parent directory) when present so `PSNR`/`SSIM`/`FSIM` match other benchmark suites identically; otherwise falls back to `scikit-image` (or built-in NumPy/OpenCV) for `PSNR`/`SSIM` and `torch` + `piq` for `FSIM`.
- **Optional Python packages for evaluation (`eval_tesseract_reading_v3.py`):**
  - `rapidfuzz` — accelerates Levenshtein edit distance (pure-Python fallback included).
  - `scipy` — computes Kendall's τ via `scipy.stats.kendalltau` (pure-Python fallback included).
  - `pyfftw` — optional speedup for FSIM depending on the installed environment.

Install typical dependencies:

```bash
python -m pip install numpy opencv-python scikit-image torch piq rapidfuzz scipy
```

Verify Tesseract is available:

```bash
tesseract --version
```

## Usage

Run commands from the `S1-Layout_Perturbation` directory.

### 1. Generate Perturbations and Image-Similarity Manifest

```bash
python make_perturbations.py \
    --dataset CORD \
    --root data/CORD \
    --out out/CORD \
    --regions auto
```

For FUNSD and SROIE, adjust `--dataset`, `--root`, and `--out`:

```bash
python make_perturbations.py \
    --dataset FUNSD \
    --root data/FUNSD \
    --out out/FUNSD \
    --regions auto

python make_perturbations.py \
    --dataset SROIE \
    --root data/SROIE \
    --out out/SROIE \
    --regions auto
```

#### `make_perturbations.py` Options

| Option | Default | Description |
| --- | --- | --- |
| `--dataset` | *(required)* | Dataset identifier (`CORD`, `FUNSD`, `SROIE`, or custom name). |
| `--root` | *(required)* | Dataset root directory. |
| `--out` | *(required)* | Output directory for images, `manifest.csv`, `skipped.csv`, and `summary.csv`. |
| `--split` | `test` | Split label written to the manifest. |
| `--limit` | `0` | Maximum number of images to process (`0` = all discovered images). |
| `--regions` | `auto` | Region/line source: `auto`, `annotations`, or `heuristics`. |
| `--bg-strategy` | `border` | Fallback background estimator: `border` or `nonink`. |
| `--fsim-strengths` | `0.02,0.05,0.10` | Comma-separated strengths at which FSIM is computed. Pass `""` to skip FSIM for a faster pilot run. |
| `--flush-every` | `20` | Write intermediate `manifest.csv` / `skipped.csv` every N manifest rows (`0` = write only at end). |

### 2. Validate Ground-Truth Visual-Line Grouping (Optional)

Before running a large OCR evaluation, you can inspect how raw annotations are grouped into visual reading-order lines without invoking Tesseract:

```bash
python ../evaluation/eval_tesseract_reading_v3.py \
    --manifest out/FUNSD/manifest.csv \
    --tessdata /usr/share/tesseract-ocr/5/tessdata_best \
    --validate-grouping 20 \
    --validate-dataset FUNSD \
    --out out/FUNSD/grouping_validation.txt
```

This writes a human-readable comparison of raw blocks vs. grouped visual lines (including merged member lists) for up to `N` unique clean images so you can tune `--group-y-overlap` or `--group-x-gap-frac` if needed.

### 3. Evaluate OCR & Reading Order with Tesseract

```bash
python ../evaluation/eval_tesseract_reading_v3.py \
    --manifest out/CORD/manifest.csv \
    --tessdata /usr/share/tesseract-ocr/5/tessdata_best \
    --psm 3 \
    --oem 1 \
    --out out/CORD/reading_psm3.csv
```

Replace `--tessdata` with the trained-data directory on your machine (for example `/usr/share/tesseract-ocr/5/tessdata_best` on Linux or your local Tesseract `tessdata` path on Windows).

The evaluator caches clean-image OCR and ground-truth results per unique `clean_path`, so each clean image is only OCR-processed once across all its perturbation variants.

#### `eval_tesseract_reading_v3.py` Options

| Option | Default | Description |
| --- | --- | --- |
| `--manifest` | *(required)* | Path to `manifest.csv` produced by `make_perturbations.py`. |
| `--tessdata` | *(required)* | Path to the Tesseract `tessdata` directory. |
| `--out` | *(required)* | Output CSV path (or `.txt` report path when using `--validate-grouping`). |
| `--psm` | `3` | Tesseract page segmentation mode. |
| `--oem` | `1` | Tesseract OCR engine mode. |
| `--lang` | `eng` | OCR language code. |
| `--no-group-entities` | `False` | Ablation flag: disable visual-line grouping and use raw annotation blocks/entities. |
| `--group-y-overlap` | `0.5` | Minimum vertical overlap ratio required to merge boxes into the same visual-line y-band. |
| `--group-x-gap-frac` | `0.10` | Maximum horizontal gap (as a fraction of page width) before splitting a y-band into separate sub-lines on FUNSD. |
| `--min-coverage-warn` | `0.5` | Warn in the console summary if a cell's mean reading-order line coverage drops below this value. |
| `--unstable-dcer-warn` | `-2.0` | Warn in the console summary if a cell's mean ΔCER (in percentage points) is below this threshold. |
| `--validate-grouping` | `0` | Dump `N` unique clean samples comparing raw blocks vs. grouped visual lines to `--out`, then exit. |
| `--validate-dataset` | `FUNSD` | Dataset filter for `--validate-grouping`: `FUNSD`, `CORD`, `SROIE`, or `ALL`. |
| `--flush-every` | `20` | Write intermediate CSV results every N kept rows (`0` disables intermediate flushing). |
| `--progress-every` | `50` | Print progress every N manifest rows (`0` disables progress prints). |
| `--limit` | `0` | Limit evaluation to the first N manifest rows (`0` = all rows). |

## Outputs

### Perturbation Stage (`make_perturbations.py`)

```text
<out>/
├── manifest.csv
├── skipped.csv          # created only when one or more attempts are skipped
├── summary.csv
└── <DATASET>/
    ├── block_displacement/
    │   ├── 0.01/*.png
    │   ├── 0.02/*.png
    │   └── 0.03/*.png
    └── line_compression/
        ├── 0.02/*.png
        ├── 0.05/*.png
        └── 0.10/*.png
```

- **`manifest.csv`**: one row per generated variant (`dataset`, `split`, `image_id`, `perturbation`, `strength`, `clean_path`, `perturbed_path`, `psnr`, `ssim`, `fsim`, `region_source`, `detail`).
- **`skipped.csv`**: skipped perturbation attempts with `reason` and diagnostic `detail`.
- **`summary.csv`**: per `(perturbation, strength)` summary with sample counts and `mean_psnr`, `mean_ssim`, `min_ssim`, `n_fsim`, `mean_fsim`, and `min_fsim`.

### Evaluation Stage (`eval_tesseract_reading_v3.py`)

The output CSV contains 33 columns per evaluated clean/perturbed pair:

| Columns | Meaning |
| --- | --- |
| `dataset`, `split`, `image_id`, `perturbation`, `strength` | Sample and perturbation identifiers copied from the manifest. |
| `gt_granularity` | Ground-truth unit used for evaluation: `line`, `entity`, or `none`. |
| `clean_cer`, `pert_cer`, `d_cer` | Character Error Rate on clean and perturbed images, plus `pert - clean`. |
| `clean_wer`, `pert_wer`, `d_wer` | Word Error Rate on clean and perturbed images, plus `pert - clean`. |
| `clean_bow_f1`, `pert_bow_f1`, `d_bow_f1` | Order-insensitive Bag-of-Words F1 on clean and perturbed images, plus `pert - clean`. |
| `clean_ro_ed`, `pert_ro_ed`, `d_ro_ed`, `d_ro_ed_common` | Normalized reading-order edit distance, raw delta, and common-subset delta. |
| `clean_kendall_tau`, `pert_kendall_tau`, `d_kendall_tau`, `d_kendall_tau_common` | Kendall's τ rank correlation, raw delta, and common-subset delta. |
| `clean_lcs_ratio`, `pert_lcs_ratio`, `d_lcs_ratio`, `d_lcs_ratio_common` | Longest Common Subsequence ratio, raw delta, and common-subset delta. |
| `clean_coverage`, `pert_coverage`, `d_coverage` | Fraction of ground-truth lines matched by OCR output, plus `pert - clean`. |
| `psnr`, `ssim`, `fsim` | Image-similarity values passed through from `manifest.csv`. |

At the end of a run, `eval_tesseract_reading_v3.py` also prints:
- A **dynamic grid completeness check** reporting how many images have all `(perturbation, strength)` cells present in the manifest.
- An **aggregate summary table** grouped by `(dataset, perturbation, strength)`, reporting `ΔRO*`, `Δτ*`, and `ΔLCS*` using the common-subset deltas.
- **Diagnostic warnings** for cells with low reading-order coverage (`< --min-coverage-warn`) or unexpected negative `ΔCER` (`< --unstable-dcer-warn`).

## Metrics

### Transcription Metrics

Before computing CER and WER, consecutive whitespace is collapsed and leading/trailing whitespace is trimmed on both reference and hypothesis text.

- **Character Error Rate (CER):**

  $$\text{CER} = \frac{d_{\text{Lev}}(r_{\text{chars}}, h_{\text{chars}})}{\max(1, |r_{\text{chars}}|)}$$

- **Word Error Rate (WER):**

  $$\text{WER} = \frac{d_{\text{Lev}}(r_{\text{words}}, h_{\text{words}})}{\max(1, |r_{\text{words}}|)}$$

- **Bag-of-Words F1 (`bow_f1`):** Multiset token F1 over lowercase alphanumeric (`\w+`) tokens. Because it is insensitive to token order, comparing `d_bow_f1` against `d_cer`/`d_wer` separates character/word recognition errors from pure reading-order scrambling.

For all metrics, $\Delta m = m_{\text{perturbed}} - m_{\text{clean}}$. Higher `d_cer` / `d_wer` / `d_ro_ed` indicates worse performance, whereas lower `d_bow_f1` / `d_kendall_tau` / `d_lcs_ratio` / `d_coverage` indicates worse performance.

### Reading-Order Metrics

1. **Line normalization & matching:** Each ground-truth line and predicted Tesseract line is lowercased, stripped of extra whitespace around `/ - : , .`, and matched greedily 1-to-1 (highest similarity first) when similarity $\ge 0.35$, where similarity is the maximum of normalized Levenshtein similarity, substring containment similarity (for strings of length $\ge 3$), and character-level LCS similarity.
2. **Order evaluation:** When ground truth has a valid reading order and at least 2 lines match, let $O$ be the list of matched ground-truth line indices ordered by their predicted OCR line index, and $T = \text{sorted}(O)$:
   - **RO-ED (`ro_ed`):** $d_{\text{Lev}}(O, T) / |O|$ (lower is better; `0` = exact order).
   - **Kendall's τ (`kendall_tau`):** rank correlation between $O$ and $T$ in $[-1, 1]$ (higher is better; `1` = exact order).
   - **LCS ratio (`lcs_ratio`):** $\text{LCS}(O, T) / |O|$ in $(0, 1]$ (higher is better; `1` = exact order).
   - **Coverage (`coverage`):** $|M| / |L_{\text{GT}}|$, the fraction of ground-truth lines matched.
   - When reading order is unavailable or fewer than 2 lines match, `ro_ed`, `kendall_tau`, and `lcs_ratio` are left blank (`NaN` internally).
3. **Common-subset deltas (`*_common`):** To avoid survivorship bias when perturbations cause lines to be dropped (changing the set of matched lines), `d_ro_ed_common`, `d_kendall_tau_common`, and `d_lcs_ratio_common` recompute the three order scores strictly on the intersection of ground-truth lines matched in *both* clean and perturbed outputs (blank if fewer than 2 common lines match).

## Ground-Truth Loading & Visual-Line Grouping

`eval_tesseract_reading_v3.py` converts heterogeneous dataset annotations into reading-order visual lines via y-band clustering (`group_blocks_to_lines`): boxes are clustered into horizontal y-bands using running-mean vertical bounds (`--group-y-overlap`, default `0.5`) with a `2.5×` height-ratio guard (preventing rotated vertical IDs or multi-line boxes from merging across lines), sorted top-to-bottom, and sorted left-to-right within each band.

| Dataset / Format | Default Behavior (Grouping Enabled) | With `--no-group-entities` | Reading Order |
| --- | --- | --- | --- |
| **FUNSD** (`form`) | Extracts word-level boxes (falling back to entity box) and clusters into visual lines, splitting bands on gaps `> --group-x-gap-frac × page_width` (`granularity=line`). | Uses raw `form` entity entries as listed (`granularity=entity`). | Enabled |
| **CORD v2** (`valid_line`) | Extracts word-level quad boxes and merges same-row semantic fields (e.g., item + price) into full visual receipt lines without x-gap splitting (`granularity=line`). | Uses raw `valid_line` entries sorted top-to-bottom (`granularity=line`). | Enabled |
| **SROIE** (`box/*.txt`) | Parses 8-coordinate quads and transcripts, merging same-row boxes into full visual receipt lines without x-gap splitting (`granularity=line`). | Uses raw `.txt` box lines as listed (`granularity=line`). | Enabled |
| **CORD v1** (`gt_parse`) | Recursively flattens string values from the `gt_parse` tree (`granularity=none`). | Same (`granularity=none`). | Disabled (`N/A`) |
| **Fallback JSON** | Recursively collects string-valued `text` fields (`granularity=none`). | Same (`granularity=none`). | Disabled (`N/A`) |
