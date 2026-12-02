#!/usr/bin/env python3
"""Fail-fast validation for pure-text calibration on LLaVA-NeXT."""

from __future__ import annotations

from calibration_answers import (qa_turns, qa_normalize, qa_text_record, qa_check_length, qa_preprocess, qa_t5_check, CalibrationAnswerError)

import argparse
import json
import os
from pathlib import Path
from typing import Any


TEXT_KEYS = ("text", "text_input", "prompt", "question", "caption")


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read valid JSON from {path}: {exc}") from exc


def extract_text(row, index):
    normalized = qa_text_record(row, index)
    return normalized["text"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--task-split-path", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", required=True)
    parser.add_argument("--nsamples", type=int, required=True)
    parser.add_argument("--require-eval", action="store_true")
    args = parser.parse_args()

    required_code = (
        args.project_dir / "llava/evaluate.py",
        args.project_dir / "llava/pruners/data_loader.py",
        args.project_dir / "llava/pruners/wanda_pruner.py",
        args.project_dir / "llava/pruners/layer_single_base_pruner.py",
    )
    for path in required_code:
        if not path.is_file():
            raise SystemExit(f"Required TAMP file is missing: {path}")

    config_path = args.model_path / "config.json"
    if not config_path.is_file():
        raise SystemExit(f"LLaVA model config is missing: {config_path}")
    config = read_json(config_path)
    architectures = " ".join(config.get("architectures", []))
    model_type = str(config.get("model_type", ""))
    if "llava" not in (architectures + " " + model_type).lower():
        raise SystemExit(
            f"{args.model_path} does not identify itself as a LLaVA model."
        )
    if config.get("num_hidden_layers") != 32 or config.get("hidden_size") != 4096:
        raise SystemExit(
            "Text-TAMP runner is pinned to the LLaVA-NeXT Llama-3 8B "
            "backbone (32 layers, hidden_size=4096); config reports "
            f"num_hidden_layers={config.get('num_hidden_layers')}, "
            f"hidden_size={config.get('hidden_size')}."
        )
    weight_files = (
        list(args.model_path.glob("*.safetensors"))
        + list(args.model_path.glob("pytorch_model*.bin"))
    )
    if not weight_files:
        raise SystemExit(
            f"No model weight shards were found under {args.model_path}."
        )

    if args.require_eval:
        vision_tower = config.get("mm_vision_tower")
        if not isinstance(vision_tower, str) or not vision_tower:
            raise SystemExit(
                "LLaVA config has no mm_vision_tower, so image benchmarks "
                "cannot be evaluated."
            )
        vision_path = Path(vision_tower).expanduser()
        if vision_path.is_absolute() and not vision_path.is_dir():
            raise SystemExit(
                f"Configured local vision tower is missing: {vision_path}"
            )

        eval_files = (
            args.project_dir / "scripts/eval/mmbench_en_dev_local.sh",
            args.project_dir / "lmms_tasks/mmbench_en_dev_local.yaml",
            args.project_dir / "lmms_tasks/mmbench_local_utils.py",
        )
        for path in eval_files:
            if not path.is_file():
                raise SystemExit(f"MMBench eval integration is missing: {path}")
        mmbench_file = Path(
            os.environ.get(
                "TAMP_MMBENCH_FILE",
                str(
                    args.project_dir
                    / "MMBench_eval/en/dev-00000-of-00001.parquet"
                ),
            )
        )
        if not mmbench_file.is_file():
            raise SystemExit(f"MMBench en/dev parquet is missing: {mmbench_file}")

    rows = read_json(args.data_path)
    if not isinstance(rows, list) or not rows:
        raise SystemExit("Text calibration JSON must be a non-empty list.")
    for index, row in enumerate(rows):
        extract_text(row, index)

    task_split = read_json(args.task_split_path)
    if not isinstance(task_split, dict):
        raise SystemExit("Task split JSON must be an object.")
    ranges: list[tuple[int, int, str]] = []
    for source in args.sources:
        bounds = task_split.get(source)
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or not all(isinstance(value, int) for value in bounds)
        ):
            raise SystemExit(
                f"Task {source!r} must map to integer [start, end] bounds."
            )
        start, end = bounds
        if not 0 <= start < end <= len(rows):
            raise SystemExit(
                f"Task {source!r} range [{start}, {end}) is invalid for "
                f"{len(rows)} rows."
            )
        if end - start < args.nsamples:
            raise SystemExit(
                f"Task {source!r} has {end - start} rows, fewer than "
                f"--nsamples={args.nsamples}."
            )
        ranges.append((start, end, source))

    ordered = sorted(ranges)
    for (_, previous_end, previous), (start, _, source) in zip(
        ordered, ordered[1:]
    ):
        if start < previous_end:
            raise SystemExit(
                f"Task ranges overlap: {previous!r} and {source!r}."
            )

    print(
        "Pure-text calibration preflight OK: "
        f"model={args.model_path}, rows={len(rows)}, "
        f"sources={','.join(args.sources)}, nsamples={args.nsamples}, "
        f"eval_checked={args.require_eval}"
    )


if __name__ == "__main__":
    main()
