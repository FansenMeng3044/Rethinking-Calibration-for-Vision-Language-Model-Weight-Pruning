#!/usr/bin/env python3
"""Validate a saved joint or separate TAMP checkpoint before evaluation."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from safetensors import safe_open


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read valid JSON from {path}: {exc}") from exc


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def llm_rowwise_rounding_bound(
    model: Path, weight_map: dict[str, str]
) -> tuple[int, int, float]:
    """Return Linear elements, rows, and the worst row-floor sparsity error.

    The inherited Wanda kernel chooses ``int(columns * sparsity)`` entries in
    every row.  DAS can assign an exact global real-valued budget, but the
    realized binary mask may differ by less than one element per row.
    """

    keys_by_shard: dict[str, list[str]] = defaultdict(list)
    for key, shard in weight_map.items():
        if key.startswith("model.layers.") and key.endswith(".weight"):
            keys_by_shard[shard].append(key)

    total_elements = 0
    total_rows = 0
    for shard, keys in keys_by_shard.items():
        with safe_open(model / shard, framework="pt", device="cpu") as handle:
            for key in keys:
                shape = handle.get_slice(key).get_shape()
                if len(shape) != 2:
                    continue
                rows, columns = map(int, shape)
                total_rows += rows
                total_elements += rows * columns

    require(total_elements > 0, "No LLM Linear weights found in checkpoint")
    return total_elements, total_rows, total_rows / total_elements


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--pruned-model", type=Path, required=True)
    parser.add_argument("--mode", choices=("joint", "separate"), required=True)
    parser.add_argument("--target-sparsity", type=float, required=True)
    parser.add_argument("--expected-task", required=True)
    parser.add_argument("--expected-samples", type=int, required=True)
    args = parser.parse_args()

    for model in (args.base_model, args.pruned_model):
        require(model.is_dir(), f"Model directory is missing: {model}")
        require(
            (model / "config.json").is_file(),
            f"Model config is missing: {model / 'config.json'}",
        )

    required_saved_files = (
        "model.safetensors.index.json",
        "tokenizer_config.json",
        "sparity_dict.yaml",
        "tamp_metadata.json",
    )
    for filename in required_saved_files:
        path = args.pruned_model / filename
        require(path.is_file() and path.stat().st_size > 0, f"Missing {path}")

    metadata = read_json(args.pruned_model / "tamp_metadata.json")
    index = read_json(
        args.pruned_model / "model.safetensors.index.json"
    )
    weight_map = index.get("weight_map")
    require(isinstance(weight_map, dict) and weight_map, "Invalid weight map")
    shards = sorted(set(weight_map.values()))
    for shard in shards:
        path = args.pruned_model / shard
        require(
            path.is_file() and path.stat().st_size > 0,
            f"Saved checkpoint shard is missing or empty: {path}",
        )
    linear_elements, linear_rows, rounding_bound = (
        llm_rowwise_rounding_bound(args.pruned_model, weight_map)
    )

    expected_modality = "multimodal" if args.mode == "joint" else "text"
    require(metadata.get("algorithm") == "TAMP", "Not a TAMP checkpoint")
    require(
        metadata.get("prune_method_requested") == "tamp",
        "Checkpoint was not created through the locked TAMP alias",
    )
    require(
        metadata.get("calibration_modality") == expected_modality,
        "Calibration modality mismatch: "
        f"{metadata.get('calibration_modality')!r} != "
        f"{expected_modality!r}",
    )
    require(
        metadata.get("calibration_task") == args.expected_task,
        "Calibration task mismatch: "
        f"{metadata.get('calibration_task')!r} != "
        f"{args.expected_task!r}",
    )
    require(
        metadata.get("num_samples") == args.expected_samples,
        "Calibration sample count mismatch: "
        f"{metadata.get('num_samples')!r} != {args.expected_samples}",
    )
    require(
        metadata.get("token_selection") == "amia"
        and metadata.get("score_method") == "density_sum"
        and metadata.get("sparsity_ratio_granularity") == "layer",
        "Saved model does not record the complete TAMP AMIA + DAS contract",
    )
    target = float(metadata.get("target_llm_sparsity", math.nan))
    achieved = float(metadata.get("achieved_llm_linear_sparsity", math.nan))
    require(
        math.isfinite(target)
        and math.isclose(target, args.target_sparsity, abs_tol=1e-12),
        f"Recorded target sparsity {target} != {args.target_sparsity}",
    )
    require(
        math.isfinite(achieved)
        and abs(achieved - args.target_sparsity)
        <= rounding_bound + (1.0 / linear_elements),
        "Achieved LLM sparsity differs from the target by more than the "
        "strict row-wise mask-rounding bound: "
        f"achieved={achieved}, target={args.target_sparsity}, "
        f"absolute_error={abs(achieved - args.target_sparsity)}, "
        f"bound={rounding_bound}",
    )
    require(
        metadata.get("vit_sparsity_ratio") == 0,
        "TAMP checkpoint unexpectedly pruned the vision tower",
    )

    if args.mode == "separate":
        text_metadata = args.pruned_model / "tamp_text_metadata.json"
        require(text_metadata.is_file(), f"Missing {text_metadata}")
        require(
            metadata.get("text_das_definition") == "s = s_l"
            and metadata.get("text_das_importance") == "3 * (1 - s_l)",
            "Separate Text-TAMP checkpoint has the wrong DAS reduction",
        )
    else:
        require(
            metadata.get("official_multimodal_tamp") is True,
            "Joint checkpoint is not marked as multimodal TAMP",
        )

    base_config = read_json(args.base_model / "config.json")
    saved_config = read_json(args.pruned_model / "config.json")
    for key in ("architectures", "hidden_size", "num_hidden_layers"):
        require(
            base_config.get(key) == saved_config.get(key),
            f"Saved config changed {key}: "
            f"{base_config.get(key)!r} -> {saved_config.get(key)!r}",
        )
    base_model_type = str(base_config.get("model_type", ""))
    saved_model_type = str(saved_config.get("model_type", ""))
    require(
        base_model_type.startswith("llava")
        and saved_model_type in {base_model_type, "llava_llama"},
        "Saved config has an unexpected model_type normalization: "
        f"{base_model_type!r} -> {saved_model_type!r}",
    )

    print(
        json.dumps(
            {
                "mode": args.mode,
                "task": args.expected_task,
                "samples": args.expected_samples,
                "target_llm_sparsity": args.target_sparsity,
                "achieved_llm_linear_sparsity": achieved,
                "rowwise_mask_rounding": {
                    "linear_elements": linear_elements,
                    "linear_rows": linear_rows,
                    "max_absolute_sparsity_error": rounding_bound,
                    "observed_absolute_sparsity_error": abs(
                        achieved - args.target_sparsity
                    ),
                },
                "weight_tensors": len(weight_map),
                "weight_shards": len(shards),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print("TAMP saved-model validation: READY FOR EVAL")


if __name__ == "__main__":
    main()
