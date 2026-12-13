#!/usr/bin/env python3
"""
Unattended S5 (Glyph -> Layout) matched-tier perturbation runner.

Runs strictly in High -> Medium -> Low order:
  1. tier_high_glyph_high_layout : S3=high   + S1=(block_displacement 0.03, line_compression 0.10)
  2. tier_med_glyph_med_layout   : S3=medium + S1=(block_displacement 0.02, line_compression 0.05)
  3. tier_low_glyph_low_layout   : S3=low    + S1=(block_displacement 0.01, line_compression 0.02)

Features:
  - Resumable / idempotent: skips items already in manifest.csv (with existing PNG) or skipped.csv.
  - Strictly avoids debug_crops/ by reading only top-level *.png files in each S3 folder.
  - Resolves S3 annotations in json/ (CORD & FUNSD) and box/ (SROIE) properly.
  - Computes PSNR & SSIM against both S3 input (layout delta) and Clean baseline (total S5 delta).
  - Writes per-(tier, dataset) manifest.csv, skipped.csv, summary.csv, and overall s5_overall_summary.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "S1-Layout_Perturbation"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from unified_metrics import (
        compute_fsim as _unified_fsim,
        compute_psnr as _unified_psnr,
        compute_ssim as _unified_ssim,
    )
    _USE_UNIFIED_METRICS = True
except ImportError:
    _USE_UNIFIED_METRICS = False
    _unified_psnr = _unified_ssim = _unified_fsim = None

import make_perturbations as mp


TIER_CONFIGS = [
    {
        "tier": "high",
        "dir_name": "tier_high_glyph_high_layout",
        "glyph_tier": "high",
        "inputs": {
            "CORD": "perturbed_CORD_high",
            "FUNSD": "perturbed_FUNSD_high",
            "SROIE": "perturbed_SROIE_high",
        },
        "layout_specs": [
            ("block_displacement", 0.03),
            ("line_compression", 0.10),
        ],
    },
    {
        "tier": "med",
        "dir_name": "tier_med_glyph_med_layout",
        "glyph_tier": "medium",
        "inputs": {
            "CORD": "perturbed_CORD",
            "FUNSD": "perturbed_FUNSD",
            "SROIE": "perturbed_SROIE",
        },
        "layout_specs": [
            ("block_displacement", 0.02),
            ("line_compression", 0.05),
        ],
    },
    {
        "tier": "low",
        "dir_name": "tier_low_glyph_low_layout",
        "glyph_tier": "low",
        "inputs": {
            "CORD": "perturbed_CORD_low",
            "FUNSD": "perturbed_FUNSD_low",
            "SROIE": "perturbed_SROIE_low",
        },
        "layout_specs": [
            ("block_displacement", 0.01),
            ("line_compression", 0.02),
        ],
    },
]

MANIFEST_FIELDS = [
    "tier",
    "glyph_tier",
    "dataset",
    "image_id",
    "base_id",
    "perturbation",
    "strength",
    "s3_input_path",
    "clean_orig_path",
    "perturbed_path",
    "psnr_vs_s3",
    "ssim_vs_s3",
    "fsim_vs_s3",
    "psnr_vs_clean",
    "ssim_vs_clean",
    "fsim_vs_clean",
    "region_source",
    "detail",
]

SKIPPED_FIELDS = [
    "tier",
    "dataset",
    "image_id",
    "base_id",
    "perturbation",
    "strength",
    "reason",
    "detail",
]

SUMMARY_FIELDS = [
    "tier",
    "glyph_tier",
    "dataset",
    "perturbation",
    "strength",
    "n",
    "mean_psnr_vs_s3",
    "mean_ssim_vs_s3",
    "min_ssim_vs_s3",
    "mean_psnr_vs_clean",
    "mean_ssim_vs_clean",
    "min_ssim_vs_clean",
    "n_fsim",
    "mean_fsim_vs_s3",
    "mean_fsim_vs_clean",
]


def strip_perturbed_id(stem: str) -> str:
    """Convert e.g. 'test_receipt_00000_perturbed' -> 'receipt_00000'."""
    base = stem
    if base.startswith("test_"):
        base = base[len("test_"):]
    if base.endswith("_perturbed"):
        base = base[:-len("_perturbed")]
    return base


def find_clean_original(root: Path, dataset: str, base_id: str) -> Path | None:
    """Locate the unperturbed clean test image for paired S5-vs-clean metrics."""
    ds = dataset.upper()
    if ds == "CORD":
        cands = [
            root / "CORD" / "CORD" / "test" / "image" / f"{base_id}.png",
            root / "CORD" / "CORD" / "test" / "image" / f"{base_id}.jpg",
        ]
    elif ds == "FUNSD":
        cands = [
            root / "FUNSD" / "testing_data" / "images" / f"{base_id}.png",
            root / "FUNSD" / "testing_data" / "images" / f"{base_id}.jpg",
        ]
    elif ds == "SROIE":
        cands = [
            root / "SROIE2019" / "test" / "img" / f"{base_id}.jpg",
            root / "SROIE2019" / "test" / "img" / f"{base_id}.png",
        ]
    else:
        cands = []
    return next((p for p in cands if p.exists()), None)


def load_s3_annotations(in_dir: Path, img_path: Path, dataset: str) -> dict | None:
    """Load word/line/block annotations matching an S3-perturbed image."""
    ds = dataset.upper()
    stem = img_path.stem

    if ds == "SROIE":
        txt_path = in_dir / "box" / f"{stem}.txt"
        if not txt_path.exists():
            return mp.load_annotations(img_path, dataset)
        lines = []
        try:
            with open(txt_path, "r", encoding="utf-8-sig", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) >= 9:
                        try:
                            coords = list(map(int, parts[:8]))
                            xs, ys = coords[0::2], coords[1::2]
                            lines.append((min(xs), min(ys), max(xs), max(ys)))
                        except ValueError:
                            continue
        except OSError:
            return None
        if not lines:
            return None
        return {"blocks": [], "lines": sorted(lines, key=lambda b: (b[1], b[0])), "json_path": str(txt_path)}

    json_cands = [
        in_dir / "json" / f"{stem}.json",
        in_dir / f"{stem}.json",
    ]
    json_path = next((p for p in json_cands if p.exists()), None)
    if json_path is None:
        return mp.load_annotations(img_path, dataset)

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    blocks, lines = [], []
    if ds == "CORD":
        groups: dict = {}
        for vl in data.get("valid_line", []):
            word_boxes = [mp._quad_to_box(w["quad"]) for w in vl.get("words", []) if w.get("quad")]
            if not word_boxes:
                continue
            line_box = mp._union_box(word_boxes)
            lines.append(line_box)
            gid = vl.get("group_id", vl.get("sub_group_id", 0))
            groups.setdefault(gid, []).append(line_box)
        for boxes in groups.values():
            blocks.append(mp._union_box(boxes))
    elif ds == "FUNSD":
        word_boxes = []
        for form in data.get("form", []):
            box = form.get("box")
            if isinstance(box, list) and len(box) == 4:
                blocks.append(tuple(int(v) for v in box))
            for w in form.get("words", []):
                wb = w.get("box")
                if isinstance(wb, list) and len(wb) == 4:
                    word_boxes.append(tuple(int(v) for v in wb))
        lines = mp._cluster_word_boxes_into_lines(word_boxes)

    if not blocks and not lines:
        return None
    return {
        "blocks": sorted(blocks, key=lambda b: (b[1], b[0])),
        "lines": sorted(lines, key=lambda b: (b[1], b[0])),
        "json_path": str(json_path),
    }


def read_csv_rows(path: Path) -> list[dict]:
    """Read an existing CSV into a list of dicts, or return [] if absent."""
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv_atomic(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    """Write CSV via temp file + replace so interrupts never corrupt manifests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        if rows:
            w.writerows(rows)
    tmp_path.replace(path)


def compute_pair_metrics(
    ref_gray: np.ndarray | None,
    out_gray: np.ndarray,
    use_fsim: bool,
) -> tuple[str, str, str]:
    """Compute (psnr, ssim, fsim) strings between ref_gray and out_gray."""
    if ref_gray is None or ref_gray.shape != out_gray.shape:
        return "", "", ""
    if _USE_UNIFIED_METRICS:
        p = _unified_psnr(ref_gray, out_gray)
        s = _unified_ssim(ref_gray, out_gray)
    else:
        p = mp.psnr_fn(ref_gray, out_gray, data_range=255)
        s = mp.ssim_fn(ref_gray, out_gray, data_range=255)
    p_str = f"{p:.4f}" if np.isfinite(p) else "inf"
    s_str = f"{s:.6f}"
    f_str = ""
    if use_fsim:
        if _USE_UNIFIED_METRICS:
            try:
                f_str = f"{_unified_fsim(ref_gray, out_gray):.6f}"
            except Exception:
                f_str = ""
        elif mp.fsim is not None:
            try:
                f_str = f"{mp.compute_fsim_gpu(ref_gray, out_gray):.6f}"
            except Exception:
                f_str = ""
    return p_str, s_str, f_str


def summarize_rows(
    rows: list[dict],
    tier_name: str,
    glyph_tier: str,
    dataset: str,
) -> list[dict]:
    """Aggregate per-(perturbation, strength) summary metrics."""
    grouped = defaultdict(
        lambda: {
            "n": 0,
            "psnr_s3": [],
            "ssim_s3": [],
            "fsim_s3": [],
            "psnr_clean": [],
            "ssim_clean": [],
            "fsim_clean": [],
        }
    )
    for r in rows:
        key = (r["perturbation"], r["strength"])
        g = grouped[key]
        g["n"] += 1
        if r.get("psnr_vs_s3") and r["psnr_vs_s3"] != "inf":
            g["psnr_s3"].append(float(r["psnr_vs_s3"]))
        if r.get("ssim_vs_s3"):
            g["ssim_s3"].append(float(r["ssim_vs_s3"]))
        if r.get("fsim_vs_s3"):
            g["fsim_s3"].append(float(r["fsim_vs_s3"]))
        if r.get("psnr_vs_clean") and r["psnr_vs_clean"] != "inf":
            g["psnr_clean"].append(float(r["psnr_vs_clean"]))
        if r.get("ssim_vs_clean"):
            g["ssim_clean"].append(float(r["ssim_vs_clean"]))
        if r.get("fsim_vs_clean"):
            g["fsim_clean"].append(float(r["fsim_vs_clean"]))

    out = []
    for (pert, strength), g in sorted(grouped.items()):
        out.append({
            "tier": tier_name,
            "glyph_tier": glyph_tier,
            "dataset": dataset,
            "perturbation": pert,
            "strength": strength,
            "n": g["n"],
            "mean_psnr_vs_s3": f"{np.mean(g['psnr_s3']):.4f}" if g["psnr_s3"] else "",
            "mean_ssim_vs_s3": f"{np.mean(g['ssim_s3']):.6f}" if g["ssim_s3"] else "",
            "min_ssim_vs_s3": f"{np.min(g['ssim_s3']):.6f}" if g["ssim_s3"] else "",
            "mean_psnr_vs_clean": f"{np.mean(g['psnr_clean']):.4f}" if g["psnr_clean"] else "",
            "mean_ssim_vs_clean": f"{np.mean(g['ssim_clean']):.6f}" if g["ssim_clean"] else "",
            "min_ssim_vs_clean": f"{np.min(g['ssim_clean']):.6f}" if g["ssim_clean"] else "",
            "n_fsim": len(g["fsim_s3"]),
            "mean_fsim_vs_s3": f"{np.mean(g['fsim_s3']):.6f}" if g["fsim_s3"] else "",
            "mean_fsim_vs_clean": f"{np.mean(g['fsim_clean']):.6f}" if g["fsim_clean"] else "",
        })
    return out


def run_tier_dataset(
    workspace_root: Path,
    out_root: Path,
    cfg: dict,
    dataset: str,
    args: argparse.Namespace,
) -> list[dict]:
    """Run one (tier, dataset) batch with resume support."""
    tier_name = cfg["tier"]
    glyph_tier = cfg["glyph_tier"]
    in_dir = workspace_root / cfg["inputs"][dataset]
    if not in_dir.exists():
        print(f"[warn] Missing input folder {in_dir}; skipping {tier_name}/{dataset}.")
        return []

    ds_out = out_root / cfg["dir_name"] / dataset
    ds_out.mkdir(parents=True, exist_ok=True)
    manifest_path = ds_out / "manifest.csv"
    skipped_path = ds_out / "skipped.csv"
    summary_path = ds_out / "summary.csv"

    # Strict root *.png glob avoids debug_crops/
    images = sorted(in_dir.glob("*.png"))
    if args.limit > 0:
        images = images[:args.limit]
    if not images:
        print(f"[warn] No root PNGs in {in_dir}; skipping {tier_name}/{dataset}.")
        return []

    manifest_rows = read_csv_rows(manifest_path)
    skipped_rows = read_csv_rows(skipped_path)

    # Keep only valid manifest rows whose output image still exists on disk
    valid_manifest = []
    done_keys: set[tuple[str, str, str]] = set()
    for r in manifest_rows:
        p = Path(r.get("perturbed_path", ""))
        if p.exists() and p.stat().st_size > 0:
            key = (r["image_id"], r["perturbation"], r["strength"])
            if key not in done_keys:
                done_keys.add(key)
                valid_manifest.append(r)
    manifest_rows = valid_manifest

    skip_keys: set[tuple[str, str, str]] = {
        (r["image_id"], r["perturbation"], r["strength"]) for r in skipped_rows
    }

    print(
        f"\n=== [{tier_name.upper()}] {cfg['dir_name']} / {dataset} "
        f"({len(images)} images, already done={len(done_keys)}, skipped={len(skip_keys)}) ==="
    )

    counts = Counter()
    new_since_flush = 0
    t0 = time.perf_counter()

    def flush_all() -> list[dict]:
        write_csv_atomic(manifest_path, manifest_rows, MANIFEST_FIELDS)
        if skipped_rows:
            write_csv_atomic(skipped_path, skipped_rows, SKIPPED_FIELDS)
        summary = summarize_rows(manifest_rows, tier_name, glyph_tier, dataset)
        write_csv_atomic(summary_path, summary, SUMMARY_FIELDS)
        return summary

    try:
        for idx, img_path in enumerate(images, 1):
            image_id = img_path.stem
            base_id = strip_perturbed_id(image_id)

            # Quick skip before loading image if all layout specs are already processed
            pending_specs = [
                (pert, strength)
                for pert, strength in cfg["layout_specs"]
                if (image_id, pert, f"{strength:.2f}") not in done_keys
                and (image_id, pert, f"{strength:.2f}") not in skip_keys
            ]
            if not pending_specs:
                continue

            try:
                s3_bgr = mp.imread(img_path)
            except IOError as exc:
                print(f"\n[skip] cannot read {img_path}: {exc}")
                continue

            s3_gray = cv2.cvtColor(s3_bgr, cv2.COLOR_BGR2GRAY)
            bg = mp.estimate_bg(s3_bgr, args.bg_strategy)

            clean_orig_path = find_clean_original(workspace_root, dataset, base_id)
            clean_gray = None
            if clean_orig_path is not None:
                clean_bgr = cv2.imread(str(clean_orig_path), cv2.IMREAD_COLOR)
                if clean_bgr is not None:
                    clean_gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)

            ann = None
            if args.regions != "heuristics":
                ann = load_s3_annotations(in_dir, img_path, dataset)
                if ann is None and args.regions == "annotations":
                    for pert, strength in pending_specs:
                        tag = f"{strength:.2f}"
                        skipped_rows.append({
                            "tier": tier_name,
                            "dataset": dataset,
                            "image_id": image_id,
                            "base_id": base_id,
                            "perturbation": pert,
                            "strength": tag,
                            "reason": "no_annotations",
                            "detail": str(img_path),
                        })
                        skip_keys.add((image_id, pert, tag))
                        counts[(pert, "no_annotations")] += 1
                        new_since_flush += 1
                    continue

            chosen_region = None
            chosen_region_computed = False

            for pert, strength in pending_specs:
                tag = f"{strength:.2f}"
                seed = int(hashlib.md5(f"{dataset}|{base_id}|{pert}|{tag}".encode()).hexdigest()[:8], 16)
                rng = random.Random(seed)

                if pert == "block_displacement":
                    if ann is not None:
                        regions = list(ann["blocks"]) + list(ann["lines"])
                        source = "annotations"
                    else:
                        regions, source = None, "heuristics"

                    if not chosen_region_computed:
                        # Pick candidate at max S1 strength (0.03) so the exact same block
                        # is chosen consistently across high/med/low tiers and matches S1.
                        reg_seed = int(hashlib.md5(f"{dataset}|{base_id}|region".encode()).hexdigest()[:8], 16)
                        _, _pre = mp.perturb_block_displacement(
                            s3_bgr, 0.03, random.Random(reg_seed), bg, regions=regions, source=source
                        )
                        chosen_region = tuple(_pre["bbox"]) if _pre.get("reason") is None else None
                        chosen_region_computed = True

                    if chosen_region is None:
                        out, meta = None, {"reason": "no_candidate_region", "region_source": source}
                    else:
                        out, meta = mp.perturb_block_displacement(
                            s3_bgr, strength, rng, bg, regions=[chosen_region], source=source
                        )
                else:  # line_compression
                    if ann is not None:
                        lines, source = ann["lines"], "annotations"
                    else:
                        lines, source = None, "heuristics"
                    out, meta = mp.perturb_line_compression(
                        s3_bgr, strength, bg, lines=lines, source=source
                    )

                if out is None:
                    skipped_rows.append({
                        "tier": tier_name,
                        "dataset": dataset,
                        "image_id": image_id,
                        "base_id": base_id,
                        "perturbation": pert,
                        "strength": tag,
                        "reason": meta.get("reason", "unknown"),
                        "detail": str(meta),
                    })
                    skip_keys.add((image_id, pert, tag))
                    counts[(pert, meta.get("reason", "unknown"))] += 1
                    new_since_flush += 1
                    continue

                out_dir = ds_out / f"{pert}_{tag}"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"{image_id}.png"
                cv2.imwrite(str(out_path), out)

                out_gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
                if np.array_equal(s3_gray, out_gray):
                    out_path.unlink(missing_ok=True)
                    skipped_rows.append({
                        "tier": tier_name,
                        "dataset": dataset,
                        "image_id": image_id,
                        "base_id": base_id,
                        "perturbation": pert,
                        "strength": tag,
                        "reason": "identical_post_write",
                        "detail": str(meta),
                    })
                    skip_keys.add((image_id, pert, tag))
                    counts[(pert, "identical_post_write")] += 1
                    new_since_flush += 1
                    continue

                p_s3, s_s3, f_s3 = compute_pair_metrics(s3_gray, out_gray, args.fsim)
                p_cln, s_cln, f_cln = compute_pair_metrics(clean_gray, out_gray, args.fsim)

                manifest_rows.append({
                    "tier": tier_name,
                    "glyph_tier": glyph_tier,
                    "dataset": dataset,
                    "image_id": image_id,
                    "base_id": base_id,
                    "perturbation": pert,
                    "strength": tag,
                    "s3_input_path": str(img_path.resolve()),
                    "clean_orig_path": str(clean_orig_path.resolve()) if clean_orig_path else "",
                    "perturbed_path": str(out_path.resolve()),
                    "psnr_vs_s3": p_s3,
                    "ssim_vs_s3": s_s3,
                    "fsim_vs_s3": f_s3,
                    "psnr_vs_clean": p_cln,
                    "ssim_vs_clean": s_cln,
                    "fsim_vs_clean": f_cln,
                    "region_source": meta.get("region_source", ""),
                    "detail": str(meta),
                })
                done_keys.add((image_id, pert, tag))
                counts[(pert, "ok")] += 1
                new_since_flush += 1

            if args.flush_every and new_since_flush >= args.flush_every:
                write_csv_atomic(manifest_path, manifest_rows, MANIFEST_FIELDS)
                if skipped_rows:
                    write_csv_atomic(skipped_path, skipped_rows, SKIPPED_FIELDS)
                new_since_flush = 0

            if idx % 20 == 0 or idx == len(images):
                print(
                    f"  [{idx}/{len(images)}] {image_id} | "
                    f"written={len(manifest_rows)} skipped={len(skipped_rows)}",
                    flush=True,
                )
    except KeyboardInterrupt:
        print(f"\n[interrupted] Saving checkpoint for {tier_name}/{dataset}...", flush=True)
        flush_all()
        raise

    summary_rows = flush_all()

    elapsed = time.perf_counter() - t0
    print(f"Done {tier_name}/{dataset} in {elapsed:.1f}s -> {summary_path}")
    for (pert, outcome), n in sorted(counts.items()):
        print(f"  new {pert:20s} {outcome:22s} {n}")
    return summary_rows


def rebuild_overall_summary(out_root: Path) -> Path:
    """Combine all existing per-(tier, dataset) summary.csv files cleanly."""
    all_rows: list[dict] = []
    for cfg in TIER_CONFIGS:
        for ds in ("CORD", "FUNSD", "SROIE"):
            sp = out_root / cfg["dir_name"] / ds / "summary.csv"
            if sp.exists():
                all_rows.extend(read_csv_rows(sp))
    overall_path = out_root / "s5_overall_summary.csv"
    write_csv_atomic(overall_path, all_rows, SUMMARY_FIELDS)
    return overall_path


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Unattended S5 (Glyph -> Layout) runner, High -> Medium -> Low."
    )
    ap.add_argument(
        "--tiers",
        default="high,med,low",
        help="Comma-separated tier order (default: high,med,low).",
    )
    ap.add_argument(
        "--datasets",
        default="CORD,FUNSD,SROIE",
        help="Comma-separated datasets (default: CORD,FUNSD,SROIE).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("S5_glyph_then_layout"),
        help="Output root folder (default: S5_glyph_then_layout).",
    )
    ap.add_argument(
        "--regions",
        choices=["auto", "annotations", "heuristics"],
        default="auto",
        help="Region/line detection mode (default: auto).",
    )
    ap.add_argument(
        "--bg-strategy",
        choices=["border", "nonink"],
        default="border",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional per-dataset image cap for quick smoke tests (0 = all).",
    )
    ap.add_argument(
        "--flush-every",
        type=int,
        default=10,
        help="Flush manifest/skipped CSV every N new outcomes (default: 10).",
    )
    ap.add_argument(
        "--fsim",
        action="store_true",
        help="Also compute FSIM via piq (slower; disabled by default).",
    )
    args = ap.parse_args()

    workspace_root = Path(__file__).resolve().parent
    out_root = args.out if args.out.is_absolute() else (workspace_root / args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.fsim and not _USE_UNIFIED_METRICS and mp.fsim is None:
        print("[warn] --fsim requested, but neither 'unified_metrics' nor 'piq' is available; FSIM will be blank.")

    tier_map = {cfg["tier"]: cfg for cfg in TIER_CONFIGS}
    selected_tiers = [t.strip().lower() for t in args.tiers.split(",") if t.strip()]
    for t in selected_tiers:
        if t not in tier_map:
            sys.exit(f"Unknown tier '{t}'. Valid choices: {list(tier_map)}")

    selected_datasets = [d.strip().upper() for d in args.datasets.split(",") if d.strip()]
    valid_ds = {"CORD", "FUNSD", "SROIE"}
    for d in selected_datasets:
        if d not in valid_ds:
            sys.exit(f"Unknown dataset '{d}'. Valid choices: {sorted(valid_ds)}")

    t_start = time.perf_counter()
    try:
        for t in selected_tiers:
            cfg = tier_map[t]
            for ds in selected_datasets:
                run_tier_dataset(workspace_root, out_root, cfg, ds, args)
    except KeyboardInterrupt:
        overall_path = rebuild_overall_summary(out_root)
        print(f"Checkpoint saved. Partial summary -> {overall_path}")
        sys.exit(130)

    overall_path = rebuild_overall_summary(out_root)
    print(f"\nALL DONE in {time.perf_counter() - t_start:.1f}s")
    print(f"Overall summary -> {overall_path}")


if __name__ == "__main__":
    main()
