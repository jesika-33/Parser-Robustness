#!/usr/bin/env python3
"""Recompute unified 8-bit PSNR, SSIM, and FSIM (with mean +/- SD) across any scenario.

Supports two modes:
  1. --manifest <csv> : reads clean_path and perturbed_path columns (plus dataset,
     perturbation, strength/level if present) and writes unified per-image metrics
     and grouped mean +/- SD summaries.
  2. --clean-dir <dir> --perturbed-dir <dir> : recursively pairs every image under
     perturbed-dir with its matching filename under clean-dir (matched by stem or
     relative path) and outputs unified per-image CSV + grouped summary CSV.

Example (recompute S2/S4/S5/S6/S7 cleanly on unified 8-bit scale):
    python recompute_all_metrics.py \
        --clean-dir data/ \
        --perturbed-dir S7_outputs/ \
        --out-csv S7_unified_metrics.csv \
        --summary-csv S7_unified_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from unified_metrics import compute_fsim, compute_psnr, compute_ssim

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_u8(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Failed to decode {path}")
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def mean_sd(vals: list[float]) -> tuple[float, float]:
    finite = [v for v in vals if math.isfinite(v)]
    if not finite:
        return float("nan"), float("nan")
    m = sum(finite) / len(finite)
    if len(finite) < 2:
        return m, 0.0
    var = sum((v - m) ** 2 for v in finite) / (len(finite) - 1)
    return m, math.sqrt(var)


def pairs_from_manifest(manifest_path: Path) -> list[dict]:
    pairs = []
    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pairs.append({
                "group": f"{row.get('dataset', '')}|{row.get('perturbation', '')}|{row.get('strength', row.get('level', ''))}",
                "dataset": row.get("dataset", ""),
                "perturbation": row.get("perturbation", ""),
                "level": row.get("strength", row.get("level", "")),
                "image_id": row.get("image_id", Path(row["perturbed_path"]).stem),
                "clean_path": Path(row["clean_path"]),
                "perturbed_path": Path(row["perturbed_path"]),
            })
    return pairs


def _normalize_stem(stem: str) -> str:
    """Normalize S3/S5/S6/S7 stems like 'test_<id>_perturbed' back to '<id>'."""
    s = stem
    if s.endswith("_perturbed"):
        s = s[:-len("_perturbed")]
    for prefix in ("test_", "testing_data_", "train_", "val_"):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    return s


def pairs_from_dirs(clean_dir: Path, perturbed_dir: Path) -> list[dict]:
    clean_by_stem: dict[str, Path] = {}
    clean_by_norm: dict[str, Path] = {}
    for p in sorted(clean_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            clean_by_stem[p.stem] = p
            clean_by_norm[_normalize_stem(p.stem)] = p

    pairs = []
    for p in sorted(perturbed_dir.rglob("*")):
        if not (p.is_file() and p.suffix.lower() in IMG_EXTS):
            continue
        if p.parent.name.lower() == "clean":
            continue
        clean_p = (
            clean_by_stem.get(p.stem)
            or clean_by_stem.get(_normalize_stem(p.stem))
            or clean_by_norm.get(_normalize_stem(p.stem))
        )
        if clean_p is None:
            continue
        rel_parent = str(p.parent.relative_to(perturbed_dir)).replace("\\", "/")
        pairs.append({
            "group": rel_parent,
            "dataset": "",
            "perturbation": rel_parent,
            "level": "",
            "image_id": p.stem,
            "clean_path": clean_p,
            "perturbed_path": p,
        })
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser(description="Recompute unified 8-bit PSNR/SSIM/FSIM metrics")
    ap.add_argument("--manifest", type=Path, help="Input manifest CSV with clean_path & perturbed_path")
    ap.add_argument("--clean-dir", type=Path, help="Directory containing clean reference images")
    ap.add_argument("--perturbed-dir", type=Path, help="Directory containing perturbed images")
    ap.add_argument("--out-csv", required=True, type=Path, help="Output per-image metrics CSV")
    ap.add_argument("--summary-csv", required=True, type=Path, help="Output grouped mean +/- SD CSV")
    args = ap.parse_args()

    if args.manifest:
        pairs = pairs_from_manifest(args.manifest)
    elif args.clean_dir and args.perturbed_dir:
        pairs = pairs_from_dirs(args.clean_dir, args.perturbed_dir)
    else:
        ap.error("Provide either --manifest or both --clean-dir and --perturbed-dir")

    print(f"Found {len(pairs)} clean/perturbed pairs.", flush=True)

    out_rows = []
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"psnr": [], "ssim": [], "fsim": []})
    identical_count = 0

    for idx, item in enumerate(pairs, 1):
        try:
            clean = load_u8(item["clean_path"])
            pert = load_u8(item["perturbed_path"])
            if clean.shape[:2] != pert.shape[:2]:
                continue
            is_ident = bool(np.array_equal(clean, pert))
            if is_ident:
                identical_count += 1
            p = compute_psnr(clean, pert)
            s = compute_ssim(clean, pert)
            f = compute_fsim(clean, pert)
        except Exception as e:
            print(f"[warn] {item['perturbed_path']}: {e}", flush=True)
            continue

        out_rows.append({
            "group": item["group"],
            "dataset": item["dataset"],
            "perturbation": item["perturbation"],
            "level": item["level"],
            "image_id": item["image_id"],
            "pixel_identical": int(is_ident),
            "psnr_8bit": f"{p:.4f}" if math.isfinite(p) else "inf",
            "ssim_8bit": f"{s:.6f}" if math.isfinite(s) else "",
            "fsim_unified": f"{f:.6f}" if math.isfinite(f) else "",
        })
        grouped[item["group"]]["psnr"].append(p)
        grouped[item["group"]]["ssim"].append(s)
        grouped[item["group"]]["fsim"].append(f)

        if idx % 100 == 0 or idx == len(pairs):
            print(f"  [{idx}/{len(pairs)}] identical_pairs={identical_count}", flush=True)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["group", "dataset", "perturbation", "level", "image_id", "pixel_identical", "psnr_8bit", "ssim_8bit", "fsim_unified"],
        )
        w.writeheader()
        w.writerows(out_rows)

    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.summary_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "n", "psnr_mean", "psnr_sd", "ssim_mean", "ssim_sd", "fsim_mean", "fsim_sd"])
        for grp in sorted(grouped):
            pm, ps = mean_sd(grouped[grp]["psnr"])
            sm, ss = mean_sd(grouped[grp]["ssim"])
            fm, fs = mean_sd(grouped[grp]["fsim"])
            w.writerow([grp, len(grouped[grp]["ssim"]), f"{pm:.4f}", f"{ps:.4f}", f"{sm:.6f}", f"{ss:.6f}", f"{fm:.6f}", f"{fs:.6f}"])

    print(f"Wrote {args.out_csv} and {args.summary_csv} (pixel-identical pairs flagged: {identical_count}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
