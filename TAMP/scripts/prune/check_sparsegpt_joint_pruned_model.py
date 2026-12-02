#!/usr/bin/env python3
"""Validate a pure-SparseGPT checkpoint with both LLM and ViT pruning."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read valid JSON from {path}: {exc}") from exc


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--pruned-model", type=Path, required=True)
    parser.add_argument("--target-sparsity", type=float, default=0.5)
    parser.add_argument("--sparsity-tolerance", type=float, default=1e-5)
    parser.add_argument("--expected-task", required=True)
    parser.add_argument("--expected-samples", type=int, required=True)
    args = parser.parse_args()

    for model in (args.base_model, args.pruned_model):
        require(model.is_dir(), f"Model directory is missing: {model}")
        require(
            (model / "config.json").is_file(),
            f"Model config is missing: {model / 'config.json'}",
        )

    for filename in (
        "model.safetensors.index.json",
        "tokenizer_config.json",
        "sparsegpt_metadata.json",
    ):
        path = args.pruned_model / filename
        require(path.is_file() and path.stat().st_size > 0, f"Missing {path}")

    metadata = read_json(args.pruned_model / "sparsegpt_metadata.json")
    index = read_json(args.pruned_model / "model.safetensors.index.json")
    weight_map = index.get("weight_map")
    require(isinstance(weight_map, dict) and weight_map, "Invalid weight map")
    shards = sorted(set(weight_map.values()))
    for shard in shards:
        path = args.pruned_model / shard
        require(
            path.is_file() and path.stat().st_size > 0,
            f"Saved checkpoint shard is missing or empty: {path}",
        )

    require(metadata.get("algorithm") == "SparseGPT", "Not a SparseGPT checkpoint")
    require(
        metadata.get("pure_sparsegpt_contract") is True,
        "Checkpoint is not marked as pure SparseGPT",
    )
    require(
        metadata.get("prune_method_requested") == "sparsegpt"
        and metadata.get("prune_kernel") == "sparsegpt"
        and metadata.get("token_selection") == "naive"
        and metadata.get("sparsity_ratio_granularity") in (None, "none")
        and metadata.get("sparsity_dict") is None
        and metadata.get("use_variant") is False,
        "Saved model contains a non-SparseGPT selection or allocation component",
    )
    require(
        metadata.get("tamp_components")
        == {"amia": False, "das": False, "atv": False},
        "Saved model unexpectedly records TAMP/ATV components",
    )
    require(
        metadata.get("calibration_modality") == "multimodal",
        "SparseGPT joint checkpoint did not use multimodal calibration",
    )
    require(
        metadata.get("calibration_task") == args.expected_task,
        "Calibration task mismatch: "
        f"{metadata.get('calibration_task')!r} != {args.expected_task!r}",
    )
    require(
        metadata.get("num_samples") == args.expected_samples,
        "Calibration sample count mismatch: "
        f"{metadata.get('num_samples')!r} != {args.expected_samples}",
    )

    target = args.target_sparsity
    values = {
        "target_llm_sparsity": metadata.get("target_llm_sparsity"),
        "achieved_llm_linear_sparsity": metadata.get(
            "achieved_llm_linear_sparsity"
        ),
        "target_vit_sparsity": metadata.get("target_vit_sparsity"),
        "achieved_vit_linear_sparsity": metadata.get(
            "achieved_vit_linear_sparsity"
        ),
    }
    for label, raw_value in values.items():
        value = float(raw_value) if raw_value is not None else math.nan
        require(
            math.isfinite(value)
            and math.isclose(
                value,
                target,
                rel_tol=0.0,
                abs_tol=args.sparsity_tolerance,
            ),
            f"{label}={value} differs from {target} by more than "
            f"{args.sparsity_tolerance}",
        )

    base_config = read_json(args.base_model / "config.json")
    saved_config = read_json(args.pruned_model / "config.json")
    for key in ("architectures", "hidden_size", "num_hidden_layers"):
        require(
            base_config.get(key) == saved_config.get(key),
            f"Saved config changed {key}: "
            f"{base_config.get(key)!r} -> {saved_config.get(key)!r}",
        )

    print(
        json.dumps(
            {
                "algorithm": "pure SparseGPT",
                "task": args.expected_task,
                "samples": args.expected_samples,
                "llm_sparsity": values["achieved_llm_linear_sparsity"],
                "vit_sparsity": values["achieved_vit_linear_sparsity"],
                "weight_tensors": len(weight_map),
                "weight_shards": len(shards),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print("Pure-SparseGPT ViT+LLM saved-model validation: READY FOR EVAL")


if __name__ == "__main__":
    main()
