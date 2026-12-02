#!/usr/bin/env python3
"""Preflight pure-text calibration files for Qwen2-VL ATV pruning."""

from __future__ import annotations

from calibration_answers import (qa_turns, qa_normalize, qa_text_record, qa_check_length, qa_preprocess, qa_t5_check, CalibrationAnswerError)

import argparse
import json
from pathlib import Path
from typing import Any


TEXT_KEYS = ("text", "text_input", "prompt", "question", "caption")
VISUAL_FIELDS = ("image", "images", "video", "videos")
IMAGE_PLACEHOLDERS = ("<image>", "<|image_pad|>", "<|vision_start|>", "<|vision_end|>")
DEFAULT_IMAGE_TOKEN_ID = 151655


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read valid JSON from {path}: {exc}") from exc


def extract_text(row, index):
    normalized = qa_text_record(row, index)
    return normalized["text"]


def maybe_load_tokenizer(model_path: Path, skip_tokenizer_check: bool):
    if skip_tokenizer_check:
        return None
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    except Exception as exc:  # pragma: no cover - user-facing preflight detail
        raise SystemExit(f"Cannot load Qwen tokenizer from {model_path}: {exc}") from exc


def check_tokenizer_image_id(tokenizer, text: str, row_index: int, image_token_id: int) -> None:
    if tokenizer is None:
        return
    token_ids = tokenizer(text, add_special_tokens=False).input_ids
    require(
        image_token_id not in token_ids,
        f"Row {row_index} tokenizes to Qwen image token id {image_token_id}.",
    )


def check_min_token_count(tokenizer, text: str, row_index: int, min_token_count: int) -> None:
    if tokenizer is None or min_token_count <= 1:
        return
    token_ids = tokenizer(text, add_special_tokens=False).input_ids
    require(
        len(token_ids) >= min_token_count,
        f"Row {row_index} has only {len(token_ids)} token(s); "
        f"need at least {min_token_count}.",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--task-split-path", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", default=["mathvista", "mmbench", "mmmu", "okvqa"])
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--image-token-id", type=int, default=DEFAULT_IMAGE_TOKEN_ID)
    parser.add_argument(
        "--min-token-count",
        type=int,
        default=1,
        help="Minimum raw-token count per text row. Use 2 for TAMP DAS/AMIA.",
    )
    parser.add_argument("--skip-tokenizer-check", action="store_true")
    args = parser.parse_args()

    rows = read_json(args.data_path)
    splits = read_json(args.task_split_path)
    require(isinstance(rows, list), f"{args.data_path} must contain a JSON list.")
    require(isinstance(splits, dict), f"{args.task_split_path} must contain a JSON object.")

    tokenizer = maybe_load_tokenizer(args.model_path, args.skip_tokenizer_check)

    summary = {}
    for source in args.sources:
        require(source in splits, f"Missing split key {source!r}.")
        start, end = splits[source]
        require(
            isinstance(start, int) and isinstance(end, int),
            f"Split {source!r} must be [int, int], got {splits[source]!r}.",
        )
        require(
            0 <= start < end <= len(rows),
            f"Split {source!r} range [{start}, {end}) is invalid for {len(rows)} rows.",
        )
        size = end - start
        require(
            size >= args.nsamples,
            f"Split {source!r} has only {size} rows; nsamples={args.nsamples}.",
        )

        char_lengths = []
        for row_index in range(start, end):
            text = extract_text(rows[row_index], row_index)
            check_tokenizer_image_id(tokenizer, text, row_index, args.image_token_id)
            check_min_token_count(tokenizer, text, row_index, args.min_token_count)
            char_lengths.append(len(text))

        summary[source] = {
            "rows": size,
            "start": start,
            "end": end,
            "min_chars": min(char_lengths),
            "max_chars": max(char_lengths),
            "avg_chars": round(sum(char_lengths) / len(char_lengths), 2),
        }

    print(json.dumps({
        "data_path": str(args.data_path),
        "task_split_path": str(args.task_split_path),
        "nsamples": args.nsamples,
        "image_token_id": args.image_token_id,
        "min_token_count": args.min_token_count,
        "sources": summary,
        "status": "Qwen2-VL text-only calibration preflight passed",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
