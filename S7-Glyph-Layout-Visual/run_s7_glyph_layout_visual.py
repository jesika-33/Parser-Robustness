"""Build S7 outputs: apply visual perturbations after glyph then layout."""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import shutil
import statistics
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

_S2_DIR = Path(__file__).resolve().parent.parent / "S2-Visual-Perturbation"
if _S2_DIR.is_dir() and str(_S2_DIR) not in sys.path:
    sys.path.insert(0, str(_S2_DIR))

from fsim_utils import compute_psnr, compute_ssim, make_fsim_scorer
from visual_perturbations import (
    PERTURBATION_GRID,
    PERTURBATION_TYPES,
    apply_visual_perturbation,
)


ROOT = Path(__file__).resolve().parent
S5_ROOT = ROOT / "S5_glyph_then_layout" / "S5_glyph_then_layout"
DATA_ARCHIVES = {
    "CORD": (ROOT / "data" / "cord.zip", "CORD/CORD/test/image/"),
    "FUNSD": (ROOT / "data" / "funsd.zip", "dataset/testing_data/images/"),
    "SROIE": (ROOT / "data" / "sroie.zip", "SROIE2019/test/img/"),
}
TIER_INFO = {
    "tier_low_glyph_low_layout": ("low", 1),
    "tier_med_glyph_med_layout": ("medium", 2),
    "tier_high_glyph_high_layout": ("high", 3),
}
LAYOUT_TIER_STRENGTH = {
    "block_displacement": {"0.01": "low", "0.02": "medium", "0.03": "high"},
    "line_compression": {"0.02": "low", "0.05": "medium", "0.10": "high"},
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_WORKER_ZIPS: dict[str, zipfile.ZipFile] = {}


def _init_worker(data_archives: dict[str, str]) -> None:
    global _WORKER_ZIPS
    _WORKER_ZIPS = {
        dataset: zipfile.ZipFile(path) for dataset, path in data_archives.items()
    }


def _decode(data: bytes, source: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"Could not decode {source}")
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _decode_path(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    return _decode(data.tobytes(), path)


def _save_png(path: str, image: np.ndarray) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(
        ".png", image, [int(cv2.IMWRITE_PNG_COMPRESSION), 6]
    )
    if not ok:
        raise RuntimeError(f"Could not encode {dest}")
    try:
        encoded.tofile(str(dest))
    except OSError as exc:
        raise OSError(f"Could not write {dest}: {exc}") from exc


def _process_document(task: tuple) -> tuple[list[dict], list[dict]]:
    dataset, image_id, clean_member, s5_items = task
    clean = _decode(_WORKER_ZIPS[dataset].read(clean_member), clean_member)
    fsim_score = make_fsim_scorer(clean)
    rows = []
    skipped = []

    for (s5_path, glyph_tier, layout_type, layout_strength, layout_tier,
         visual_level, outputs) in s5_items:
        try:
            s5_image = _decode_path(s5_path)
        except Exception as exc:
            skipped.append(
                {
                    "dataset": dataset,
                    "image_id": image_id,
                    "glyph_tier": glyph_tier,
                    "layout_tier": layout_tier,
                    "layout_perturbation": layout_type,
                    "layout_strength": layout_strength,
                    "s5_input_path": s5_path,
                    "reason": str(exc),
                }
            )
            continue
        if s5_image.shape[:2] != clean.shape[:2]:
            raise ValueError(
                f"Shape mismatch for {dataset}/{image_id}/{glyph_tier}/"
                f"{layout_type}_{layout_strength}: clean={clean.shape}, "
                f"S5={s5_image.shape} ({s5_path})"
            )
        for perturb_type in PERTURBATION_TYPES:
            result = apply_visual_perturbation(s5_image, perturb_type, visual_level)
            if result.shape[:2] != clean.shape[:2]:
                raise ValueError(
                    f"Visual perturbation changed shape for {dataset}/{image_id}"
                )
            _save_png(outputs[perturb_type], result)
            rows.append(
                {
                    "dataset": dataset,
                    "image_id": image_id,
                    "glyph_tier": glyph_tier,
                    "layout_tier": layout_tier,
                    "layout_perturbation": layout_type,
                    "layout_strength": layout_strength,
                    "visual_perturbation": perturb_type,
                    "visual_level": visual_level,
                    "psnr": compute_psnr(clean, result),
                    "ssim": compute_ssim(clean, result),
                    "fsim": fsim_score(result),
                }
            )
    return rows, skipped


def _build_tasks(output_root: Path) -> tuple[list[tuple], dict]:
    clean_maps = {}
    clean_zips = {}
    for dataset, (archive_path, prefix) in DATA_ARCHIVES.items():
        if not archive_path.is_file():
            raise FileNotFoundError(archive_path)
        clean_zip = zipfile.ZipFile(archive_path)
        clean_zips[dataset] = clean_zip
        clean_maps[dataset] = {
            Path(name).stem: name
            for name in clean_zip.namelist()
            if name.startswith(prefix)
            and Path(name).suffix.lower() in IMAGE_EXTENSIONS
            and "/" not in name[len(prefix) :]
        }

    if not S5_ROOT.is_dir():
        raise FileNotFoundError(f"Extracted S5 folder not found: {S5_ROOT}")
    grouped = defaultdict(list)
    source_counts = defaultdict(int)
    for tier_dir in sorted(S5_ROOT.iterdir()):
        if not tier_dir.is_dir() or tier_dir.name not in TIER_INFO:
            continue
        glyph_tier, visual_level = TIER_INFO[tier_dir.name]
        for dataset_dir in sorted(tier_dir.iterdir()):
            dataset = dataset_dir.name
            if not dataset_dir.is_dir() or dataset not in DATA_ARCHIVES:
                continue
            for variant_dir in sorted(dataset_dir.iterdir()):
                if not variant_dir.is_dir():
                    continue
                try:
                    layout_type, layout_strength = variant_dir.name.rsplit("_", 1)
                except ValueError:
                    continue
                if (
                    layout_type not in LAYOUT_TIER_STRENGTH
                    or layout_strength not in LAYOUT_TIER_STRENGTH[layout_type]
                ):
                    continue
                layout_tier = LAYOUT_TIER_STRENGTH[layout_type][layout_strength]
                if layout_tier != glyph_tier:
                    raise ValueError(
                        f"Tier mismatch in {variant_dir}: glyph={glyph_tier}, layout={layout_tier}"
                    )
                for s5_path in sorted(variant_dir.iterdir()):
                    if not s5_path.is_file() or s5_path.suffix.lower() not in IMAGE_EXTENSIONS:
                        continue
                    source_stem = s5_path.stem
                    if source_stem.startswith("test_"):
                        source_stem = source_stem[5:]
                    if source_stem.endswith("_perturbed"):
                        source_stem = source_stem[: -len("_perturbed")]
                    image_id = source_stem
                    try:
                        clean_member = clean_maps[dataset][image_id]
                    except KeyError as exc:
                        raise FileNotFoundError(
                            f"No clean source image for {s5_path} (stem={image_id})"
                        ) from exc
                    outputs = {
                        perturb_type: str(
                            output_root
                            / dataset
                            / f"glyph_{glyph_tier}_layout_{layout_tier}"
                            / layout_type
                            / f"s7_{perturb_type}_l{visual_level}"
                            / s5_path.name
                        )
                        for perturb_type in PERTURBATION_TYPES
                    }
                    grouped[(dataset, image_id)].append(
                        (
                            str(s5_path),
                            glyph_tier,
                            layout_type,
                            layout_strength,
                            layout_tier,
                            visual_level,
                            outputs,
                        )
                    )
                    source_counts[
                        (dataset, glyph_tier, layout_type, layout_strength, layout_tier)
                    ] += 1

    for clean_zip in clean_zips.values():
        clean_zip.close()
    tasks = []
    for (dataset, image_id), s5_items in sorted(grouped.items()):
        tasks.append((dataset, image_id, clean_maps[dataset][image_id], s5_items))
    return tasks, dict(source_counts)


def _write_summary(output_root: Path, group_values: dict) -> None:
    columns = [
        "dataset",
        "glyph_tier",
        "layout_tier",
        "layout_perturbation",
        "layout_strength",
        "visual_perturbation",
        "visual_level",
        "n",
        "psnr_mean",
        "psnr_std",
        "ssim_mean",
        "ssim_std",
        "fsim_mean",
        "fsim_std",
    ]
    with (output_root / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for key in sorted(group_values):
            values = group_values[key]
            row = dict(zip(columns[:7], key))
            row["n"] = len(values)
            for index, metric in enumerate(("psnr", "ssim", "fsim")):
                scores = [item[index] for item in values if np.isfinite(item[index])]
                row[f"{metric}_mean"] = statistics.mean(scores) if scores else "nan"
                row[f"{metric}_std"] = statistics.pstdev(scores) if scores else "nan"
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--output", type=Path, default=ROOT / "S7-Glyph-Layout-Visual")
    parser.add_argument("--resume", action="store_true", help="resume a prior run")
    parser.add_argument("--fresh", action="store_true", help="remove and rebuild output")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.resume and args.fresh:
        parser.error("--resume and --fresh cannot be used together")

    output_root = args.output.resolve()
    if output_root.exists() and args.fresh:
        shutil.rmtree(output_root)
    elif output_root.exists() and not args.resume:
        raise FileExistsError(
            f"Output directory already exists (use --fresh to rebuild or --resume to continue): {output_root}"
        )

    tasks, source_counts = _build_tasks(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    metrics_path = output_root / "metrics.csv"
    skipped_path = output_root / "skipped_inputs.csv"
    columns = [
        "dataset",
        "image_id",
        "glyph_tier",
        "layout_tier",
        "layout_perturbation",
        "layout_strength",
        "visual_perturbation",
        "visual_level",
        "psnr",
        "ssim",
        "fsim",
    ]
    group_values = defaultdict(list)
    completed = set()
    complete_skips = []

    if args.resume:
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Cannot resume: metrics file is missing: {metrics_path}")
        with metrics_path.open("r", newline="", encoding="utf-8") as handle:
            prior_rows = list(csv.DictReader(handle))
        prior_skips = []
        if skipped_path.is_file():
            with skipped_path.open("r", newline="", encoding="utf-8") as handle:
                prior_skips = list(csv.DictReader(handle))
        by_document = defaultdict(list)
        skips_by_document = defaultdict(list)
        for row in prior_rows:
            by_document[(row["dataset"], row["image_id"])].append(row)
        for row in prior_skips:
            skips_by_document[(row["dataset"], row["image_id"])].append(row)
        expected_per_document = {
            (task[0], task[1]): len(task[3]) * len(PERTURBATION_TYPES)
            for task in tasks
        }
        complete_rows = []
        for doc_key, expected_rows in expected_per_document.items():
            rows = by_document.get(doc_key, [])
            skips = skips_by_document.get(doc_key, [])
            finite_metrics = all(
                math.isfinite(float(row[name]))
                for row in rows
                for name in ("psnr", "ssim", "fsim")
            )
            if (
                len(skips) <= expected_rows // len(PERTURBATION_TYPES)
                and len(rows)
                == (expected_rows // len(PERTURBATION_TYPES) - len(skips))
                * len(PERTURBATION_TYPES)
                and finite_metrics
            ):
                completed.add(doc_key)
                complete_rows.extend(rows)
                complete_skips.extend(skips)
        with metrics_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(complete_rows)
        skip_columns = [
            "dataset", "image_id", "glyph_tier", "layout_tier",
            "layout_perturbation", "layout_strength", "s5_input_path", "reason",
        ]
        with skipped_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=skip_columns)
            writer.writeheader()
            writer.writerows(complete_skips)
        for row in complete_rows:
            key = (
                row["dataset"],
                row["glyph_tier"],
                row["layout_tier"],
                row["layout_perturbation"],
                row["layout_strength"],
                row["visual_perturbation"],
                int(row["visual_level"]),
            )
            group_values[key].append(
                (float(row["psnr"]), float(row["ssim"]), float(row["fsim"]))
            )

    pending = [task for task in tasks if (task[0], task[1]) not in completed]
    data_archives = {dataset: str(path) for dataset, (path, _) in DATA_ARCHIVES.items()}
    file_mode = "a" if args.resume else "w"
    skip_mode = "a" if args.resume else "w"
    context = mp.get_context("spawn")
    with metrics_path.open(file_mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if not args.resume:
            writer.writeheader()
        skip_columns = [
            "dataset", "image_id", "glyph_tier", "layout_tier",
            "layout_perturbation", "layout_strength", "s5_input_path", "reason",
        ]
        with skipped_path.open(skip_mode, newline="", encoding="utf-8") as skip_handle:
            skip_writer = csv.DictWriter(skip_handle, fieldnames=skip_columns)
            if not args.resume:
                skip_writer.writeheader()
            with context.Pool(
                processes=args.workers,
                initializer=_init_worker,
                initargs=(data_archives,),
            ) as pool:
                for index, (rows, skipped) in enumerate(
                    pool.imap_unordered(_process_document, pending), 1
                ):
                    writer.writerows(rows)
                    skip_writer.writerows(skipped)
                    handle.flush()
                    skip_handle.flush()
                    for row in rows:
                        key = (
                            row["dataset"],
                            row["glyph_tier"],
                            row["layout_tier"],
                            row["layout_perturbation"],
                            row["layout_strength"],
                            row["visual_perturbation"],
                            row["visual_level"],
                        )
                        group_values[key].append((row["psnr"], row["ssim"], row["fsim"]))
                    if index % 25 == 0 or index == len(pending):
                        print(f"Processed {index}/{len(pending)} remaining clean images", flush=True)

    skipped_rows = []
    with skipped_path.open("r", newline="", encoding="utf-8") as handle:
        skipped_rows = list(csv.DictReader(handle))
    valid_source_counts = defaultdict(int, source_counts)
    for row in skipped_rows:
        key = (
            row["dataset"],
            row["glyph_tier"],
            row["layout_perturbation"],
            row["layout_strength"],
            row["layout_tier"],
        )
        valid_source_counts[key] -= 1
    valid_source_counts = {key: value for key, value in valid_source_counts.items() if value > 0}
    expected_rows = sum(valid_source_counts.values()) * len(PERTURBATION_TYPES)
    row_count = sum(len(values) for values in group_values.values())
    expected_groups = len(valid_source_counts) * len(PERTURBATION_TYPES)
    if row_count != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} metric rows, got {row_count}")
    if len(group_values) != expected_groups:
        raise RuntimeError(f"Expected {expected_groups} metric groups, got {len(group_values)}")

    _write_summary(output_root, group_values)
    metadata = {
        "scenario": "S7: glyph perturbation, then layout perturbation, then visual perturbation",
        "s5_source_folder": str(S5_ROOT),
        "matched_tiers": ["low-low-low", "medium-medium-medium", "high-high-high"],
        "visual_levels": {"low": 1, "medium": 2, "high": 3},
        "visual_perturbations": {
            perturb_type: {str(level): params for level, params in levels.items()}
            for perturb_type, levels in PERTURBATION_GRID.items()
        },
        "s5_input_images": sum(source_counts.values()),
        "undecodable_s5_inputs": len(skipped_rows),
        "composite_images": expected_rows,
        "s5_input_counts_by_dataset_tier_layout": {
            "|".join(key): value for key, value in sorted(source_counts.items())
        },
        "metric_reference": "original clean image",
        "metric_implementation": "fsim_utils.py (8-bit max_p=255 PSNR/SSIM; signed-Scharr phase-congruency FSIM with configured caps)",
    }
    (output_root / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Completed {expected_rows} S7 images and metric rows in {output_root}")
    print(f"Metrics: {metrics_path}")
    print(f"Summary: {output_root / 'summary.csv'}")
    print(f"Skipped inputs: {skipped_path}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
