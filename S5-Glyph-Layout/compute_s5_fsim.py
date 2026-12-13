#!/usr/bin/env python3
"""
Standalone, resumable FSIM back-filler for S5_glyph_then_layout/.

Populates `fsim_vs_s3` and `fsim_vs_clean` in each manifest.csv, then refreshes
per-(tier, dataset) summary.csv and s5_overall_summary.csv without touching any PNGs.

Backends:
  - unified (default): repository unified_metrics.py (8-bit signed-Scharr phase-congruency FSIM)
  - piq              : Zhang et al. 2011 FSIM via make_perturbations.compute_fsim_gpu
  - fast             : pure-OpenCV multi-scale DoG FSIM via perturbation.compute_fsim
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "S1-Layout_Perturbation", _REPO_ROOT / "S3-Glyph_Perturbation"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from unified_metrics import compute_fsim as _unified_fsim
except ImportError:
    _unified_fsim = None

import make_perturbations as mp
import run_s5_layout_on_glyph as s5


def load_gray(path_str: str) -> np.ndarray | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return img


def compute_fsim_value(
    ref_gray: np.ndarray | None,
    out_gray: np.ndarray | None,
    backend: str,
    fast_fn,
) -> str:
    if ref_gray is None or out_gray is None or ref_gray.shape != out_gray.shape:
        return ""
    if backend == "unified":
        return f"{_unified_fsim(ref_gray, out_gray):.6f}"
    if backend == "piq":
        return f"{mp.compute_fsim_gpu(ref_gray, out_gray):.6f}"
    return f"{fast_fn(ref_gray, out_gray):.6f}"


def process_manifest(
    out_root: Path,
    cfg: dict,
    dataset: str,
    backend: str,
    fast_fn,
    flush_every: int,
) -> None:
    tier_name = cfg["tier"]
    ds_out = out_root / cfg["dir_name"] / dataset
    manifest_path = ds_out / "manifest.csv"
    summary_path = ds_out / "summary.csv"
    if not manifest_path.exists():
        return

    rows = s5.read_csv_rows(manifest_path)
    if not rows:
        return

    todo = sum(
        1 for r in rows if not r.get("fsim_vs_s3") or (r.get("clean_orig_path") and not r.get("fsim_vs_clean"))
    )
    print(f"=== [{tier_name.upper()}] {dataset}: {len(rows)} rows ({todo} need FSIM, backend={backend}) ===")
    if todo == 0:
        return

    t0 = time.perf_counter()
    updated = 0
    try:
        for idx, r in enumerate(rows, 1):
            need_s3 = not r.get("fsim_vs_s3")
            need_cln = bool(r.get("clean_orig_path")) and not r.get("fsim_vs_clean")
            if not need_s3 and not need_cln:
                continue

            out_gray = load_gray(r.get("perturbed_path", ""))
            if out_gray is None:
                continue

            if need_s3:
                s3_gray = load_gray(r.get("s3_input_path", ""))
                r["fsim_vs_s3"] = compute_fsim_value(s3_gray, out_gray, backend, fast_fn)
            if need_cln:
                cln_gray = load_gray(r.get("clean_orig_path", ""))
                r["fsim_vs_clean"] = compute_fsim_value(cln_gray, out_gray, backend, fast_fn)

            updated += 1
            if flush_every and updated % flush_every == 0:
                s5.write_csv_atomic(manifest_path, rows, s5.MANIFEST_FIELDS)
                print(f"  [{idx}/{len(rows)}] updated={updated}", flush=True)
    except KeyboardInterrupt:
        print(f"\n[interrupted] Saving FSIM progress for {tier_name}/{dataset}...", flush=True)
        s5.write_csv_atomic(manifest_path, rows, s5.MANIFEST_FIELDS)
        summary_rows = s5.summarize_rows(rows, tier_name, cfg["glyph_tier"], dataset)
        s5.write_csv_atomic(summary_path, summary_rows, s5.SUMMARY_FIELDS)
        raise

    s5.write_csv_atomic(manifest_path, rows, s5.MANIFEST_FIELDS)
    summary_rows = s5.summarize_rows(rows, tier_name, cfg["glyph_tier"], dataset)
    s5.write_csv_atomic(summary_path, summary_rows, s5.SUMMARY_FIELDS)
    print(f"Done {tier_name}/{dataset} ({updated} updated in {time.perf_counter() - t0:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable FSIM back-filler for S5.")
    ap.add_argument("--tiers", default="high,med,low", help="Comma-separated tiers (default: high,med,low).")
    ap.add_argument("--datasets", default="CORD,FUNSD,SROIE", help="Comma-separated datasets.")
    ap.add_argument("--out", type=Path, default=Path("S5_glyph_then_layout"))
    ap.add_argument("--backend", choices=["unified", "piq", "fast"], default="unified")
    ap.add_argument("--flush-every", type=int, default=25)
    args = ap.parse_args()

    backend = args.backend
    fast_fn = None
    if backend == "unified" and _unified_fsim is None:
        print("[warn] 'unified_metrics' not available; falling back to 'piq'.")
        backend = "piq"
    if backend == "piq" and mp.fsim is None:
        print("[warn] 'piq' not installed; falling back to 'fast' OpenCV FSIM.")
        backend = "fast"
    if backend == "fast":
        from perturbation import compute_fsim as fast_fn  # lazy import

    workspace_root = Path(__file__).resolve().parent
    out_root = args.out if args.out.is_absolute() else (workspace_root / args.out)
    tier_map = {cfg["tier"]: cfg for cfg in s5.TIER_CONFIGS}

    selected_tiers = [t.strip().lower() for t in args.tiers.split(",") if t.strip()]
    selected_datasets = [d.strip().upper() for d in args.datasets.split(",") if d.strip()]

    try:
        for t in selected_tiers:
            for ds in selected_datasets:
                process_manifest(out_root, tier_map[t], ds, backend, fast_fn, args.flush_every)
    except KeyboardInterrupt:
        overall = s5.rebuild_overall_summary(out_root)
        print(f"Checkpoint saved. Partial summary -> {overall}")
        sys.exit(130)

    overall = s5.rebuild_overall_summary(out_root)
    print(f"\nFSIM COMPLETE. Updated overall summary -> {overall}")


if __name__ == "__main__":
    main()
