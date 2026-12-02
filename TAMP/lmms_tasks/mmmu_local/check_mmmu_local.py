#!/usr/bin/env python3
"""Fast preflight checks for the local MMMU validation benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


DOMAIN_SUBJECTS = {
    "Art and Design": ["Art", "Art_Theory", "Design", "Music"],
    "Business": ["Accounting", "Economics", "Finance", "Manage", "Marketing"],
    "Science": ["Biology", "Chemistry", "Geography", "Math", "Physics"],
    "Health and Medicine": [
        "Basic_Medical_Science",
        "Clinical_Medicine",
        "Diagnostics_and_Laboratory_Medicine",
        "Pharmacy",
        "Public_Health",
    ],
    "Humanities and Social Science": [
        "History",
        "Literature",
        "Sociology",
        "Psychology",
    ],
    "Tech and Engineering": [
        "Agriculture",
        "Architecture_and_Engineering",
        "Computer_Science",
        "Electronics",
        "Energy_and_Power",
        "Materials",
        "Mechanical_Engineering",
    ],
}
EXPECTED_SUBJECTS = {
    subject for subjects in DOMAIN_SUBJECTS.values() for subject in subjects
}
REQUIRED_COLUMNS = {
    "id",
    "question",
    "options",
    "answer",
    "question_type",
    "image_1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(
            "/private/workspace/hycui/project/Tamp/MMMU_single_image"
        ),
    )
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--expected-examples", type=int, default=900)
    return parser.parse_args()


def _weight_files(model_path: Path) -> list[Path]:
    patterns = (
        "*.safetensors",
        "*.bin",
        "*safetensors.index.json",
        "*bin.index.json",
    )
    return sorted(
        {
            path
            for pattern in patterns
            for path in model_path.glob(pattern)
            if path.is_file()
        }
    )


def main() -> None:
    args = parse_args()
    root = args.dataset_root.resolve()
    if not root.is_dir():
        raise SystemExit(f"MMMU dataset root not found: {root}")

    shards = sorted(root.glob("*/validation-*.parquet"))
    subjects = {path.parent.name for path in shards}
    missing_subjects = sorted(EXPECTED_SUBJECTS - subjects)
    unexpected_subjects = sorted(subjects - EXPECTED_SUBJECTS)
    if missing_subjects or unexpected_subjects:
        raise SystemExit(
            "MMMU subject mismatch: "
            f"missing={missing_subjects}, unexpected={unexpected_subjects}"
        )

    shard_counts: dict[str, int] = {}
    row_count = 0
    reference_schema = None
    for shard in shards:
        parquet = pq.ParquetFile(shard)
        columns = set(parquet.schema_arrow.names)
        missing_columns = sorted(REQUIRED_COLUMNS - columns)
        if missing_columns:
            raise SystemExit(
                f"{shard}: required columns missing: {missing_columns}"
            )
        if reference_schema is None:
            reference_schema = parquet.schema_arrow
        elif parquet.schema_arrow != reference_schema:
            raise SystemExit(f"{shard}: schema differs from the first shard")

        rows = parquet.metadata.num_rows
        row_count += rows
        shard_counts[shard.parent.name] = (
            shard_counts.get(shard.parent.name, 0) + rows
        )

    if row_count != args.expected_examples:
        raise SystemExit(
            f"MMMU validation row count is {row_count}; "
            f"expected {args.expected_examples}"
        )

    summary: dict[str, Any] = {
        "dataset_root": str(root),
        "subjects": len(subjects),
        "validation_shards": len(shards),
        "validation_examples": row_count,
        "examples_per_subject": shard_counts,
    }

    if args.model_path is not None:
        model_path = args.model_path.resolve()
        config_path = model_path / "config.json"
        weights = _weight_files(model_path) if model_path.is_dir() else []
        if not config_path.is_file():
            raise SystemExit(f"Model config not found: {config_path}")
        if not weights:
            raise SystemExit(f"No model weights found under: {model_path}")
        summary["model"] = {
            "path": str(model_path),
            "config": str(config_path),
            "weight_files": len(weights),
        }

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("MMMU preflight: READY")


if __name__ == "__main__":
    main()
