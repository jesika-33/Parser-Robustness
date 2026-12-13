"""Build S6 (glyph perturbation followed by visual perturbation) outputs."""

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
from pathlib import Path

import cv2
import numpy as np

_S2_DIR = Path(__file__).resolve().parent.parent / "S2-Visual-Perturbation"
if _S2_DIR.is_dir() and str(_S2_DIR) not in sys.path:
    sys.path.insert(0, str(_S2_DIR))

from fsim_utils import compute_psnr, compute_ssim, make_fsim_scorer
from visual_perturbations import (
    LEVELS,
    PERTURBATION_GRID,
    PERTURBATION_TYPES,
    apply_visual_perturbation,
)


ROOT = Path(__file__).resolve().parent
GLYPH_ARCHIVE = ROOT / "Glyph Perturbations-20261201T122054Z-1-001.zip"
DATA_ARCHIVES = {
    "CORD": (ROOT / "data" / "cord.zip", "CORD/CORD/test/image/"),
    "FUNSD": (ROOT / "data" / "funsd.zip", "dataset/testing_data/images/"),
    "SROIE": (ROOT / "data" / "sroie.zip", "SROIE2019/test/img/"),
}
GLYPH_STRENGTHS = ("low", "medium", "high")
MATCHED_VISUAL_LEVEL = {"low": 1, "medium": 2, "high": 3}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_WORKER_ZIPS: dict[str, zipfile.ZipFile] = {}


def _init_worker(glyph_archive: str, data_archives: dict[str, str]) -> None:
    global _WORKER_ZIPS
    _WORKER_ZIPS = {"glyph": zipfile.ZipFile(glyph_archive)}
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
    # Lossless compression keeps image pixels unchanged and limits the large
    # storage footprint of high-resolution noisy SROIE outputs.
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
    dataset, image_id, clean_member, glyph_members, output_specs = task
    clean = _decode(_WORKER_ZIPS[dataset].read(clean_member), clean_member)
    fsim_score = make_fsim_scorer(clean)
    rows = []

    for strength in GLYPH_STRENGTHS:
        glyph_member = glyph_members[strength]
        glyph = _decode(_WORKER_ZIPS["glyph"].read(glyph_member), glyph_member)
        if glyph.shape[:2] != clean.shape[:2]:
            raise ValueError(
                f"Shape mismatch for {dataset}/{image_id}/{strength}: "
                f"clean={clean.shape}, glyph={glyph.shape}"
            )
        level = MATCHED_VISUAL_LEVEL[strength]
        for perturb_type in PERTURBATION_TYPES:
            result = apply_visual_perturbation(glyph, perturb_type, level)
            if result.shape[:2] != clean.shape[:2]:
                raise ValueError(
                    f"Visual perturbation changed shape for {dataset}/{image_id}"
                )
            output_path = output_specs[(strength, perturb_type)]
            _save_png(output_path, result)
            rows.append(
                {
                    "dataset": dataset,
                    "image_id": image_id,
                    "glyph_strength": strength,
                    "visual_perturbation": perturb_type,
                    "visual_level": level,
                    "psnr": compute_psnr(clean, result),
                    "ssim": compute_ssim(clean, result),
                    "fsim": fsim_score(result),
                }
            )
    return rows


def _build_tasks(output_root: Path) -> list[tuple]:
    glyph_zip = zipfile.ZipFile(GLYPH_ARCHIVE)
    glyph_names = set(glyph_zip.namelist())
    tasks = []
    for dataset, (data_zip_path, clean_prefix) in DATA_ARCHIVES.items():
        clean_zip = zipfile.ZipFile(data_zip_path)
        clean_members = sorted(
            name
            for name in clean_zip.namelist()
            if name.startswith(clean_prefix)
            and Path(name).suffix.lower() in IMAGE_EXTENSIONS
            and "/" not in name[len(clean_prefix) :]
        )
        if not clean_members:
            raise RuntimeError(f"No clean images found for {dataset} in {data_zip_path}")

        for clean_member in clean_members:
            image_id = Path(clean_member).stem
            glyph_members = {}
            output_specs = {}
            for strength in GLYPH_STRENGTHS:
                tier = "" if strength == "medium" else f"_{strength}"
                glyph_member = (
                    f"Glyph Perturbations/perturbed_{dataset}{tier}/"
                    f"test_{image_id}_perturbed.png"
                )
                if glyph_member not in glyph_names:
                    raise FileNotFoundError(f"Missing glyph input in archive: {glyph_member}")
                glyph_members[strength] = glyph_member
                level = MATCHED_VISUAL_LEVEL[strength]
                for perturb_type in PERTURBATION_TYPES:
                    folder = (
                        output_root
                        / dataset
                        / f"glyph_{strength}"
                        / f"s6_{perturb_type}_l{level}"
                    )
                    output_specs[(strength, perturb_type)] = str(
                        folder / Path(glyph_member).name
                    )

            tasks.append(
                (dataset, image_id, clean_member, glyph_members, output_specs)
            )
        clean_zip.close()
    glyph_zip.close()
    return tasks


def _write_summary(output_root: Path, group_values: dict) -> None:
    summary_path = output_root / "summary.csv"
    columns = [
        "dataset",
        "glyph_strength",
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
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for key in sorted(group_values):
            values = group_values[key]
            row = dict(zip(columns[:4], key))
            row["n"] = len(values)
            for index, metric in enumerate(("psnr", "ssim", "fsim")):
                scores = [item[index] for item in values if np.isfinite(item[index])]
                row[f"{metric}_mean"] = statistics.mean(scores) if scores else "nan"
                row[f"{metric}_std"] = statistics.pstdev(scores) if scores else "nan"
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--output", type=Path, default=ROOT / "S6-Glyph-Visual")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume a prior run in the output directory, retaining complete image results",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="remove and rebuild the output directory",
    )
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
    for required in [GLYPH_ARCHIVE, *(item[0] for item in DATA_ARCHIVES.values())]:
        if not required.is_file():
            raise FileNotFoundError(required)

    tasks = _build_tasks(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    metrics_path = output_root / "metrics.csv"
    columns = [
        "dataset",
        "image_id",
        "glyph_strength",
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
            raise FileNotFoundError(
                f"Cannot resume: metrics file is missing: {metrics_path}"
            )
        with metrics_path.open("r", newline="", encoding="utf-8") as handle:
            prior_rows = list(csv.DictReader(handle))
        by_document = defaultdict(list)
        for row in prior_rows:
            by_document[(row["dataset"], row["image_id"])].append(row)
        complete_rows = []
        rows_per_document = len(GLYPH_STRENGTHS) * len(PERTURBATION_TYPES)
        for doc_key, rows in by_document.items():
            if len(rows) == rows_per_document:
                completed.add(doc_key)
                complete_rows.extend(rows)
        with metrics_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(complete_rows)
        for row in complete_rows:
            key = (
                row["dataset"],
                row["glyph_strength"],
                row["visual_perturbation"],
                int(row["visual_level"]),
            )
            group_values[key].append(
                (float(row["psnr"]), float(row["ssim"]), float(row["fsim"]))
            )

    pending_tasks = [task for task in tasks if (task[0], task[1]) not in completed]
    data_archives = {
        dataset: str(path) for dataset, (path, _) in DATA_ARCHIVES.items()
    }
    context = mp.get_context("spawn")
    file_mode = "a" if args.resume else "w"
    with metrics_path.open(file_mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if not args.resume:
            writer.writeheader()
        with context.Pool(
            processes=args.workers,
            initializer=_init_worker,
            initargs=(str(GLYPH_ARCHIVE), data_archives),
        ) as pool:
            for index, rows in enumerate(
                pool.imap_unordered(_process_document, pending_tasks), 1
            ):
                writer.writerows(rows)
                for row in rows:
                    key = (
                        row["dataset"],
                        row["glyph_strength"],
                        row["visual_perturbation"],
                        row["visual_level"],
                    )
                    group_values[key].append(
                        (row["psnr"], row["ssim"], row["fsim"])
                    )
                if index % 25 == 0 or index == len(pending_tasks):
                    print(
                        f"Processed {index}/{len(pending_tasks)} remaining source images",
                        flush=True,
                    )

    expected_groups = (
        len(DATA_ARCHIVES)
        * len(GLYPH_STRENGTHS)
        * len(PERTURBATION_TYPES)
    )
    expected_rows = sum(len(group) for group in group_values.values())
    if len(group_values) != expected_groups:
        raise RuntimeError(f"Expected {expected_groups} metric groups, got {len(group_values)}")
    if expected_rows != (
        len(tasks) * len(GLYPH_STRENGTHS) * len(PERTURBATION_TYPES)
    ):
        raise RuntimeError(f"Unexpected metric row count: {expected_rows}")
    _write_summary(output_root, group_values)
    metadata = {
        "scenario": "S6: glyph perturbation first, visual perturbation second",
        "glyph_strengths": list(GLYPH_STRENGTHS),
        "matched_visual_levels": MATCHED_VISUAL_LEVEL,
        "visual_perturbations": {
            perturb_type: {str(level): params for level, params in levels.items()}
            for perturb_type, levels in PERTURBATION_GRID.items()
        },
        "image_count": len(tasks),
        "composite_images": expected_rows,
        "metric_reference": "original clean image",
        "metric_implementation": "fsim_utils.py (8-bit max_p=255 PSNR/SSIM; signed-Scharr phase-congruency FSIM with configured caps)",
    }
    (output_root / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Completed {expected_rows} S6 images and metric rows in {output_root}")
    print(f"Metrics: {metrics_path}")
    print(f"Summary: {output_root / 'summary.csv'}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
