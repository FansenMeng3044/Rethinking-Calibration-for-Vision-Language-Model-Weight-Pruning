#!/usr/bin/env python3
"""Materialize the exact official ShareGPT4V calibration rows and images."""

import argparse
import hashlib
import json
import os
import shutil
import tarfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image


OFFICIAL_START = 171_820
OFFICIAL_END = 173_746


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_json_dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def require_sharegpt4v_boundary(rows: list[dict]) -> None:
    if len(rows) <= OFFICIAL_END:
        raise ValueError(
            f"Official raw JSON has only {len(rows)} rows; expected more than "
            f"{OFFICIAL_END}"
        )
    for index in range(OFFICIAL_START, OFFICIAL_END):
        image = rows[index].get("image")
        if not isinstance(image, str) or not image.startswith("sharegpt4v/"):
            raise ValueError(
                f"Official ShareGPT4V boundary mismatch at row {index}: "
                f"{image!r}"
            )
    for index in (OFFICIAL_START - 1, OFFICIAL_END):
        image = rows[index].get("image")
        if isinstance(image, str) and image.startswith("sharegpt4v/"):
            raise ValueError(
                f"ShareGPT4V extends beyond the asserted boundary at row {index}"
            )


def safe_target(image_root: Path, relative_path: str) -> Path:
    posix_path = PurePosixPath(relative_path)
    if posix_path.is_absolute() or ".." in posix_path.parts:
        raise ValueError(f"Unsafe image path: {relative_path!r}")
    target = (image_root / Path(*posix_path.parts)).resolve()
    root = image_root.resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Image target escapes root: {target}")
    return target


def archive_member_candidates(name: str) -> tuple[str, ...]:
    normalized = name.lstrip("./")
    prefix = "llava_next_raw_format/"
    if normalized.startswith(prefix):
        return normalized, normalized[len(prefix) :]
    return (normalized,)


def extract_selected_images(
    archive_paths: list[Path],
    image_root: Path,
    selected_images: list[str],
) -> dict[str, str]:
    remaining = {
        relative_path
        for relative_path in selected_images
        if not safe_target(image_root, relative_path).is_file()
    }
    found_in: dict[str, str] = {}
    for archive_path in archive_paths:
        if not remaining:
            break
        print(
            f"Scanning {archive_path.name}; "
            f"{len(remaining)} selected image(s) remain"
        )
        with tarfile.open(archive_path, "r:gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                relative_path = next(
                    (
                        candidate
                        for candidate in archive_member_candidates(member.name)
                        if candidate in remaining
                    ),
                    None,
                )
                if relative_path is None:
                    continue
                target = safe_target(image_root, relative_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(f"{target.name}.tmp.{os.getpid()}")
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError(
                        f"Could not read {member.name} from {archive_path}"
                    )
                with source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output, 16 * 1024 * 1024)
                os.replace(temporary, target)
                found_in[relative_path] = archive_path.name
                remaining.remove(relative_path)
    if remaining:
        preview = ", ".join(sorted(remaining)[:10])
        raise FileNotFoundError(
            f"{len(remaining)} selected ShareGPT4V images were not present in "
            f"the downloaded archives; first missing: {preview}"
        )
    return found_in


def validate_image(path: Path) -> tuple[int, int, str]:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        width, height = image.size
        image_format = image.format or "unknown"
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions for {path}: {width}x{height}")
    return width, height, image_format


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-json", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--task-split-out", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--nsamples", type=int, default=128)
    args = parser.parse_args()

    if args.nsamples <= 0 or args.nsamples > OFFICIAL_END - OFFICIAL_START:
        raise ValueError(f"Invalid --nsamples: {args.nsamples}")
    if not args.raw_json.is_file():
        raise FileNotFoundError(args.raw_json)
    archives = sorted(args.archive_dir.glob("llava_next_raw_format_images_*.tar.gz"))
    if len(archives) != 11:
        raise FileNotFoundError(
            f"Expected all 11 official image archives, found {len(archives)} "
            f"under {args.archive_dir}"
        )

    print(f"Loading official raw JSON: {args.raw_json}")
    with args.raw_json.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        raise ValueError("Official raw JSON must be a list")
    require_sharegpt4v_boundary(rows)

    rng = np.random.RandomState(args.seed)
    selected_indices = rng.choice(
        np.arange(OFFICIAL_START, OFFICIAL_END),
        size=args.nsamples,
        replace=False,
    ).tolist()
    selected_rows = [rows[index] for index in selected_indices]
    selected_images = [row["image"] for row in selected_rows]
    if len(set(selected_images)) != len(selected_images):
        raise ValueError("Official sampled ShareGPT4V rows contain duplicate images")

    split = {"sharegpt4v": [OFFICIAL_START, OFFICIAL_END]}
    if args.task_split_out.exists():
        with args.task_split_out.open(encoding="utf-8") as handle:
            existing_split = json.load(handle)
        if existing_split != split:
            raise FileExistsError(
                f"Refusing to replace a different task split: "
                f"{args.task_split_out}"
            )
    else:
        atomic_json_dump(args.task_split_out, split)

    args.image_root.mkdir(parents=True, exist_ok=True)
    found_in = extract_selected_images(
        archives, args.image_root, selected_images
    )
    image_records = []
    for index, row in zip(selected_indices, selected_rows):
        relative_path = row["image"]
        path = safe_target(args.image_root, relative_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        width, height, image_format = validate_image(path)
        image_records.append(
            {
                "source_record_index": index,
                "source_record_id": row.get("id"),
                "relative_path": relative_path,
                "sha256": sha256_file(path),
                "width": width,
                "height": height,
                "format": image_format,
                "archive": found_in.get(relative_path, "already_materialized"),
            }
        )

    manifest = {
        "schema_version": 1,
        "dataset_repo": "lmms-lab/LLaVA-NeXT-Data",
        "dataset_subfolder": "llava_next_raw_format",
        "calibration_source": "sharegpt4v",
        "source_boundary_derivation": (
            "maximal contiguous image-prefix run sharegpt4v in the official "
            "llava_next_raw_format_processed.json"
        ),
        "task_split": split,
        "seed": args.seed,
        "nsamples": args.nsamples,
        "sample_select": "numpy RandomState.choice without replacement",
        "selected_indices": selected_indices,
        "selected_rows_sha256": sha256_json(selected_rows),
        "raw_json": str(args.raw_json.resolve()),
        "raw_json_sha256": sha256_file(args.raw_json),
        "image_root": str(args.image_root.resolve()),
        "images": image_records,
        "all_selected_images_readable": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if args.manifest_out.exists():
        with args.manifest_out.open(encoding="utf-8") as handle:
            previous = json.load(handle)
        stable_fields = (
            "dataset_repo",
            "calibration_source",
            "task_split",
            "seed",
            "nsamples",
            "selected_indices",
            "selected_rows_sha256",
            "raw_json_sha256",
        )
        if any(previous.get(key) != manifest.get(key) for key in stable_fields):
            raise FileExistsError(
                f"Refusing to replace a different calibration manifest: "
                f"{args.manifest_out}"
            )
    atomic_json_dump(args.manifest_out, manifest)
    print(
        f"Official ShareGPT4V calibration ready: {args.nsamples} rows, "
        f"{args.nsamples} readable images"
    )
    print(f"Task split: {args.task_split_out}")
    print(f"Manifest:   {args.manifest_out}")


if __name__ == "__main__":
    main()
