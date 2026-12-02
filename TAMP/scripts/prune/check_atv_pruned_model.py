#!/usr/bin/env python3
"""Validate a saved ATV LLaVA checkpoint before benchmark evaluation."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read valid JSON from {path}: {exc}") from exc


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def compare_tensor_group(
    base_model: Path,
    pruned_model: Path,
    base_map: dict[str, str],
    pruned_map: dict[str, str],
    keys: list[str],
    label: str,
) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for key in keys:
        require(key in pruned_map, f"Saved checkpoint is missing {label}: {key}")
        groups[(base_map[key], pruned_map[key])].append(key)

    equal = 0
    mismatches: list[str] = []
    dtypes: set[str] = set()
    for (base_shard, pruned_shard), group_keys in groups.items():
        with safe_open(
            base_model / base_shard, framework="pt", device="cpu"
        ) as base_file, safe_open(
            pruned_model / pruned_shard, framework="pt", device="cpu"
        ) as pruned_file:
            for key in group_keys:
                base_tensor = base_file.get_tensor(key)
                pruned_tensor = pruned_file.get_tensor(key)
                dtypes.add(str(base_tensor.dtype))
                if (
                    base_tensor.dtype == pruned_tensor.dtype
                    and base_tensor.shape == pruned_tensor.shape
                    and torch.equal(base_tensor, pruned_tensor)
                ):
                    equal += 1
                else:
                    mismatches.append(key)

    require(
        not mismatches,
        f"{label} changed after LLM-only ATV pruning; first mismatches: "
        + ", ".join(mismatches[:5]),
    )
    return {
        "total": len(keys),
        "bitwise_equal": equal,
        "dtypes": sorted(dtypes),
    }


def validate_metadata(
    metadata: dict[str, Any],
    config: dict[str, Any],
    mode: str,
    target_sparsity: float,
    expected_task: str,
    expected_samples: int,
    allow_legacy_metadata: bool,
) -> dict[str, Any]:
    require(metadata.get("algorithm") == "ATV-Pruning", "Not an ATV checkpoint")
    require(
        metadata.get("uniform_sparsity") is True,
        "ATV checkpoint is not marked as uniform sparsity",
    )
    require(
        metadata.get("calibration_task") == expected_task,
        "Calibration task mismatch: "
        f"{metadata.get('calibration_task')!r} != {expected_task!r}",
    )
    require(
        metadata.get("num_samples") == expected_samples,
        "Calibration sample count mismatch: "
        f"{metadata.get('num_samples')!r} != {expected_samples}",
    )

    achieved = float(metadata.get("achieved_llm_linear_sparsity", math.nan))
    require(
        math.isfinite(achieved)
        and math.isclose(achieved, target_sparsity, abs_tol=1e-12),
        f"Achieved LLM sparsity {achieved} != target {target_sparsity}",
    )

    stats = metadata.get("layer_statistics")
    expected_layers = int(config.get("num_hidden_layers", 0))
    require(
        isinstance(stats, list) and len(stats) == expected_layers,
        f"Expected {expected_layers} ATV layer statistics, got "
        f"{None if not isinstance(stats, list) else len(stats)}",
    )

    expected_modality = "multimodal" if mode == "joint" else "text"
    recorded_modality = metadata.get("calibration_modality")
    if not allow_legacy_metadata:
        require(
            recorded_modality == expected_modality,
            f"Calibration modality {recorded_modality!r} != "
            f"{expected_modality!r}",
        )

    for index, layer in enumerate(stats):
        visual_counts = layer.get("visual_tokens")
        selected_counts = layer.get("selected_visual_tokens")
        require(
            isinstance(visual_counts, list)
            and isinstance(selected_counts, list)
            and len(visual_counts) == len(selected_counts) == expected_samples,
            f"Layer {index} has invalid visual-token statistics",
        )
        if mode == "joint":
            require(
                all(int(value) > 0 for value in visual_counts),
                f"Joint ATV layer {index} contains no visual tokens",
            )
            require(
                layer.get("mean_cosine_distance") is not None,
                f"Joint ATV layer {index} has no visual cosine distance",
            )
            require(
                all(
                    0 <= int(selected) <= int(available)
                    for selected, available in zip(
                        selected_counts, visual_counts
                    )
                ),
                f"Joint ATV layer {index} selected invalid visual-token counts",
            )
        else:
            require(
                all(int(value) == 0 for value in visual_counts),
                f"Text-only ATV layer {index} contains visual tokens",
            )
            require(
                all(int(value) == 0 for value in selected_counts),
                f"Text-only ATV layer {index} selected visual tokens",
            )
            require(
                layer.get("mean_cosine_distance") is None
                and layer.get("selection_scale") is None,
                f"Text-only ATV layer {index} fabricated visual selection data",
            )
            if not allow_legacy_metadata:
                require(
                    layer.get("mode") == "text_only_zero_visual",
                    f"Text-only ATV layer {index} has wrong mode",
                )

    return {
        "layers": len(stats),
        "achieved_llm_linear_sparsity": achieved,
        "calibration_modality": recorded_modality,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--pruned-model", type=Path, required=True)
    parser.add_argument("--mode", choices=("joint", "separate"), required=True)
    parser.add_argument("--target-sparsity", type=float, required=True)
    parser.add_argument("--expected-task", required=True)
    parser.add_argument("--expected-samples", type=int, required=True)
    parser.add_argument("--allow-legacy-metadata", action="store_true")
    args = parser.parse_args()

    for model in (args.base_model, args.pruned_model):
        require(model.is_dir(), f"Model directory is missing: {model}")
        for filename in (
            "config.json",
            "model.safetensors.index.json",
        ):
            require((model / filename).is_file(), f"Missing {model / filename}")
    metadata_path = args.pruned_model / "atv_metadata.json"
    require(metadata_path.is_file(), f"Missing {metadata_path}")

    config = read_json(args.pruned_model / "config.json")
    metadata = read_json(metadata_path)
    base_map = read_json(
        args.base_model / "model.safetensors.index.json"
    )["weight_map"]
    pruned_map = read_json(
        args.pruned_model / "model.safetensors.index.json"
    )["weight_map"]

    for shard in sorted(set(pruned_map.values())):
        require(
            (args.pruned_model / shard).is_file(),
            f"Saved checkpoint shard is missing: {args.pruned_model / shard}",
        )

    metadata_summary = validate_metadata(
        metadata=metadata,
        config=config,
        mode=args.mode,
        target_sparsity=args.target_sparsity,
        expected_task=args.expected_task,
        expected_samples=args.expected_samples,
        allow_legacy_metadata=args.allow_legacy_metadata,
    )

    vision_keys = sorted(key for key in base_map if "vision_tower" in key)
    projector_keys = sorted(key for key in base_map if "mm_projector" in key)
    require(vision_keys, "Base checkpoint contains no vision-tower tensors")
    require(projector_keys, "Base checkpoint contains no projector tensors")

    summary = {
        "mode": args.mode,
        "task": args.expected_task,
        "samples": args.expected_samples,
        "metadata": metadata_summary,
        "vision_tower": compare_tensor_group(
            args.base_model,
            args.pruned_model,
            base_map,
            pruned_map,
            vision_keys,
            "vision-tower tensor",
        ),
        "mm_projector": compare_tensor_group(
            args.base_model,
            args.pruned_model,
            base_map,
            pruned_map,
            projector_keys,
            "multimodal-projector tensor",
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("ATV saved-model validation: READY FOR EVAL")


if __name__ == "__main__":
    main()
