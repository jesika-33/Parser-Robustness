"""Build S4 outputs: apply matched visual perturbations after layout changes."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import shutil
import statistics
import sys
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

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
LAYOUT_ARCHIVE = ROOT / "Layout Perturbations-20261203T122048Z-1-001.zip"
DATA_ARCHIVES = {
    "CORD": (ROOT / "data" / "cord.zip", "CORD/CORD/test/image/"),
    "FUNSD": (ROOT / "data" / "funsd.zip", "dataset/testing_data/images/"),
    "SROIE": (ROOT / "data" / "sroie.zip", "SROIE2019/test/img/"),
}
LAYOUT_LEVELS = {
    "block_displacement": {"0.01": "low", "0.02": "medium", "0.03": "high"},
    "line_compression": {"0.02": "low", "0.05": "medium", "0.10": "high"},
}
VISUAL_LEVELS = {"low": 1, "medium": 2, "high": 3}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_WORKER_ZIPS: dict[str, zipfile.ZipFile] = {}


def _init_worker(layout_archive: str, data_archives: dict[str, str]) -> None:
    global _WORKER_ZIPS
    _WORKER_ZIPS = {"layout": zipfile.ZipFile(layout_archive)}
    _WORKER_ZIPS.update(
        {dataset: zipfile.ZipFile(path) for dataset, path in data_archives.items()}
    )


def _decode(data: bytes, source: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"Could not decode {source}")
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _save_png(path: str, image: np.ndarray) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Lossless compression preserves the perturbation output pixels.
    ok, encoded = cv2.imencode(
        ".png", image, [int(cv2.IMWRITE_PNG_COMPRESSION), 6]
    )
    if not ok:
        raise RuntimeError(f"Could not encode {dest}")
    try:
        encoded.tofile(str(dest))
    except OSError as exc:
        raise OSError(f"Could not write {dest}: {exc}") from exc


def _process_document(task: tuple) -> list[dict]:
    dataset, image_id, clean_member, layout_items = task
    clean = _decode(_WORKER_ZIPS[dataset].read(clean_member), clean_member)
    fsim_score = make_fsim_scorer(clean)
    rows = []

    for layout_member, layout_type, layout_strength, layout_tier, visual_level, outputs in layout_items:
        layout_image = _decode(_WORKER_ZIPS["layout"].read(layout_member), layout_member)
        if layout_image.shape[:2] != clean.shape[:2]:
            raise ValueError(
                f"Shape mismatch for {dataset}/{image_id}/{layout_type}/{layout_strength}: "
                f"clean={clean.shape}, layout={layout_image.shape}"
            )
        for perturb_type in PERTURBATION_TYPES:
            result = apply_visual_perturbation(layout_image, perturb_type, visual_level)
            if result.shape[:2] != clean.shape[:2]:
                raise ValueError(
                    f"Visual perturbation changed shape for {dataset}/{image_id}"
                )
            _save_png(outputs[perturb_type], result)
            rows.append(
                {
                    "dataset": dataset,
                    "image_id": image_id,
                    "layout_perturbation": layout_type,
                    "layout_strength": layout_strength,
                    "layout_tier": layout_tier,
                    "visual_perturbation": perturb_type,
                    "visual_level": visual_level,
                    "psnr": compute_psnr(clean, result),
                    "ssim": compute_ssim(clean, result),
                    "fsim": fsim_score(result),
                }
            )
    return rows


def _build_tasks(output_root: Path) -> tuple[list[tuple], dict]:
    layout_zip = zipfile.ZipFile(LAYOUT_ARCHIVE)
    layout_names = set(layout_zip.namelist())
    clean_zips = {}
    clean_maps = {}
    for dataset, (archive_path, prefix) in DATA_ARCHIVES.items():
        clean_zip = zipfile.ZipFile(archive_path)
        clean_zips[dataset] = clean_zip
        clean_maps[dataset] = {
            Path(name).stem: name
            for name in clean_zip.namelist()
            if name.startswith(prefix)
            and Path(name).suffix.lower() in IMAGE_EXTENSIONS
            and "/" not in name[len(prefix) :]
        }

    grouped = defaultdict(list)
    layout_counts = defaultdict(int)
    for member in sorted(layout_names):
        path = PurePosixPath(member)
        parts = path.parts
        if (
            len(parts) != 6
            or parts[0] != "Layout Perturbations"
            or path.suffix.lower() not in IMAGE_EXTENSIONS
        ):
            continue
        dataset, layout_type, layout_strength = parts[2], parts[3], parts[4]
        if dataset not in DATA_ARCHIVES:
            raise ValueError(f"Unknown dataset in layout archive: {member}")
        if layout_type not in LAYOUT_LEVELS or layout_strength not in LAYOUT_LEVELS[layout_type]:
            raise ValueError(f"Unknown layout perturbation tier: {member}")
        image_id = path.stem
        try:
            clean_member = clean_maps[dataset][image_id]
        except KeyError as exc:
            raise FileNotFoundError(
                f"No clean source image for layout image {member}"
            ) from exc
        layout_tier = LAYOUT_LEVELS[layout_type][layout_strength]
        visual_level = VISUAL_LEVELS[layout_tier]
        outputs = {
            perturb_type: str(
                output_root
                / dataset
                / layout_type
                / f"layout_{layout_tier}_{layout_strength}"
                / f"s4_{perturb_type}_l{visual_level}"
                / path.name
            )
            for perturb_type in PERTURBATION_TYPES
        }
        grouped[(dataset, image_id)].append(
            (member, layout_type, layout_strength, layout_tier, visual_level, outputs)
        )
        layout_counts[(dataset, layout_type, layout_strength, layout_tier)] += 1

    for clean_zip in clean_zips.values():
        clean_zip.close()
    layout_zip.close()

    tasks = []
    for (dataset, image_id), layout_items in sorted(grouped.items()):
        clean_member = clean_maps[dataset][image_id]
        tasks.append((dataset, image_id, clean_member, layout_items))
    return tasks, dict(layout_counts)


def _write_summary(output_root: Path, group_values: dict) -> None:
    columns = [
        "dataset",
        "layout_perturbation",
        "layout_strength",
        "layout_tier",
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
            row = dict(zip(columns[:6], key))
            row["n"] = len(values)
            for index, metric in enumerate(("psnr", "ssim", "fsim")):
                scores = [item[index] for item in values if np.isfinite(item[index])]
                row[f"{metric}_mean"] = statistics.mean(scores) if scores else "nan"
                row[f"{metric}_std"] = statistics.pstdev(scores) if scores else "nan"
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--output", type=Path, default=ROOT / "S4-Layout-Visual")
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
    for required in [LAYOUT_ARCHIVE, *(item[0] for item in DATA_ARCHIVES.values())]:
        if not required.is_file():
            raise FileNotFoundError(required)

    tasks, layout_counts = _build_tasks(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    metrics_path = output_root / "metrics.csv"
    columns = [
        "dataset",
        "image_id",
        "layout_perturbation",
        "layout_strength",
        "layout_tier",
        "visual_perturbation",
        "visual_level",
        "psnr",
        "ssim",
        "fsim",
    ]
    group_values = defaultdict(list)
    completed = set()

    if args.resume:
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Cannot resume: metrics file is missing: {metrics_path}")
        with metrics_path.open("r", newline="", encoding="utf-8") as handle:
            prior_rows = list(csv.DictReader(handle))
        by_document = defaultdict(list)
        for row in prior_rows:
            by_document[(row["dataset"], row["image_id"])].append(row)
        expected_per_document = {
            (task[0], task[1]): len(task[3]) * len(PERTURBATION_TYPES)
            for task in tasks
        }
        complete_rows = []
        for doc_key, rows in by_document.items():
            if len(rows) == expected_per_document.get(doc_key):
                completed.add(doc_key)
                complete_rows.extend(rows)
        with metrics_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(complete_rows)
        for row in complete_rows:
            key = (
                row["dataset"],
                row["layout_perturbation"],
                row["layout_strength"],
                row["layout_tier"],
                row["visual_perturbation"],
                int(row["visual_level"]),
            )
            group_values[key].append(
                (float(row["psnr"]), float(row["ssim"]), float(row["fsim"]))
            )

    pending = [task for task in tasks if (task[0], task[1]) not in completed]
    archive_paths = {dataset: str(path) for dataset, (path, _) in DATA_ARCHIVES.items()}
    file_mode = "a" if args.resume else "w"
    context = mp.get_context("spawn")
    with metrics_path.open(file_mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if not args.resume:
            writer.writeheader()
        with context.Pool(
            processes=args.workers,
            initializer=_init_worker,
            initargs=(str(LAYOUT_ARCHIVE), archive_paths),
        ) as pool:
            for index, rows in enumerate(pool.imap_unordered(_process_document, pending), 1):
                writer.writerows(rows)
                for row in rows:
                    key = (
                        row["dataset"],
                        row["layout_perturbation"],
                        row["layout_strength"],
                        row["layout_tier"],
                        row["visual_perturbation"],
                        row["visual_level"],
                    )
                    group_values[key].append((row["psnr"], row["ssim"], row["fsim"]))
                if index % 25 == 0 or index == len(pending):
                    print(f"Processed {index}/{len(pending)} remaining clean images", flush=True)

    expected_rows = sum(layout_counts.values()) * len(PERTURBATION_TYPES)
    row_count = sum(len(values) for values in group_values.values())
    expected_groups = len(layout_counts) * len(PERTURBATION_TYPES)
    if row_count != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} metric rows, got {row_count}")
    if len(group_values) != expected_groups:
        raise RuntimeError(f"Expected {expected_groups} metric groups, got {len(group_values)}")
    _write_summary(output_root, group_values)
    metadata = {
        "scenario": "S4: layout perturbation first, visual perturbation second",
        "layout_archive": LAYOUT_ARCHIVE.name,
        "layout_strength_tiers": LAYOUT_LEVELS,
        "matched_visual_levels": VISUAL_LEVELS,
        "visual_perturbations": {
            perturb_type: {str(level): params for level, params in levels.items()}
            for perturb_type, levels in PERTURBATION_GRID.items()
        },
        "layout_image_count": sum(layout_counts.values()),
        "composite_images": expected_rows,
        "metric_reference": "original clean image",
        "metric_implementation": "fsim_utils.py (8-bit max_p=255 PSNR/SSIM; signed-Scharr phase-congruency FSIM with configured caps)",
    }
    (output_root / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Completed {expected_rows} S4 images and metric rows in {output_root}")
    print(f"Metrics: {metrics_path}")
    print(f"Summary: {output_root / 'summary.csv'}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
