#!/usr/bin/env python3
"""Validate a saved Qwen2-VL checkpoint after ATV/TAMP pruning."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open


LLM_LINEAR_RE = re.compile(
    r"^model\.layers\.\d+\."
    r"(?:(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj))|"
    r"(?:mlp\.(?:gate_proj|up_proj|down_proj)))\.weight$"
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read valid JSON from {path}: {exc}") from exc


def read_weight_map(model_dir: Path) -> dict[str, str]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = read_json(index_path)
        weight_map = index.get("weight_map")
        require(isinstance(weight_map, dict), f"Invalid weight map in {index_path}")
        return dict(weight_map)

    safetensors_files = sorted(model_dir.glob("*.safetensors"))
    require(safetensors_files, f"No safetensors weights found under {model_dir}")
    weight_map: dict[str, str] = {}
    for shard in safetensors_files:
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                weight_map[key] = shard.name
    return weight_map


def require_model_files(model_dir: Path) -> None:
    require(model_dir.is_dir(), f"Model directory is missing: {model_dir}")
    for filename in ("config.json", "preprocessor_config.json", "tokenizer_config.json"):
        require((model_dir / filename).is_file(), f"Missing {model_dir / filename}")
    require(
        (model_dir / "model.safetensors.index.json").is_file()
        or any(model_dir.glob("*.safetensors")),
        f"Missing safetensors model weights under {model_dir}",
    )


def grouped_keys(
    base_map: dict[str, str],
    pruned_map: dict[str, str],
    keys: list[str],
) -> dict[tuple[str, str], list[str]]:
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for key in keys:
        require(key in base_map, f"Base checkpoint is missing tensor: {key}")
        require(key in pruned_map, f"Pruned checkpoint is missing tensor: {key}")
        groups[(base_map[key], pruned_map[key])].append(key)
    return groups


def compare_visual_tensors(
    base_model: Path,
    pruned_model: Path,
    base_map: dict[str, str],
    pruned_map: dict[str, str],
) -> dict[str, Any]:
    visual_keys = sorted(key for key in base_map if key.startswith("visual."))
    require(visual_keys, "Base Qwen2-VL checkpoint contains no visual tensors")

    equal = 0
    mismatches: list[str] = []
    dtypes: set[str] = set()
    for (base_shard, pruned_shard), keys in grouped_keys(
        base_map, pruned_map, visual_keys
    ).items():
        with safe_open(
            base_model / base_shard, framework="pt", device="cpu"
        ) as base_file, safe_open(
            pruned_model / pruned_shard, framework="pt", device="cpu"
        ) as pruned_file:
            for key in keys:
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
        "Visual tensors changed during Qwen2-VL LLM pruning; first mismatches: "
        + ", ".join(mismatches[:8]),
    )
    return {
        "total": len(visual_keys),
        "bitwise_equal": equal,
        "dtypes": sorted(dtypes),
    }


def compute_llm_sparsity(
    pruned_model: Path,
    pruned_map: dict[str, str],
) -> dict[str, Any]:
    llm_keys = sorted(key for key in pruned_map if LLM_LINEAR_RE.match(key))
    require(llm_keys, "No Qwen2-VL LLM projection weights matched for sparsity check")

    total = 0
    zeros = 0
    per_tensor: list[dict[str, Any]] = []
    by_shard: dict[str, list[str]] = defaultdict(list)
    for key in llm_keys:
        by_shard[pruned_map[key]].append(key)

    for shard, keys in by_shard.items():
        with safe_open(pruned_model / shard, framework="pt", device="cpu") as handle:
            for key in keys:
                tensor = handle.get_tensor(key)
                require(tensor.ndim == 2, f"Expected 2D LLM weight, got {key} {tensor.shape}")
                tensor_total = tensor.numel()
                tensor_zeros = int(torch.count_nonzero(tensor == 0).item())
                total += tensor_total
                zeros += tensor_zeros
                per_tensor.append(
                    {
                        "name": key,
                        "total": tensor_total,
                        "zeros": tensor_zeros,
                        "sparsity": tensor_zeros / tensor_total,
                    }
                )

    sparsity = zeros / total
    return {
        "tensors": len(llm_keys),
        "total": total,
        "zeros": zeros,
        "sparsity": sparsity,
        "min_tensor_sparsity": min(item["sparsity"] for item in per_tensor),
        "max_tensor_sparsity": max(item["sparsity"] for item in per_tensor),
    }


def check_run_metadata(
    pruned_model: Path,
    method: str,
    expected_task: str,
    expected_samples: int,
    target_sparsity: float,
    calibration_modality: str,
    require_metadata: bool,
) -> dict[str, Any]:
    metadata_path = pruned_model / "qwen_prune_run_metadata.json"
    if not metadata_path.is_file():
        require(not require_metadata, f"Missing run metadata: {metadata_path}")
        return {"present": False}

    metadata = read_json(metadata_path)
    require(metadata.get("method") == method, "Run metadata method mismatch")
    require(metadata.get("calibration_task") == expected_task, "Run metadata task mismatch")
    require(
        int(metadata.get("nsamples", -1)) == expected_samples,
        "Run metadata sample count mismatch",
    )
    recorded = float(metadata.get("sparsity_ratio", math.nan))
    require(
        math.isfinite(recorded)
        and math.isclose(recorded, target_sparsity, rel_tol=0.0, abs_tol=1e-12),
        "Run metadata sparsity mismatch",
    )
    recorded_modality = metadata.get("calibration_modality")
    if recorded_modality is None:
        require(
            calibration_modality == "multimodal",
            "Run metadata is missing calibration_modality",
        )
    else:
        require(
            recorded_modality == calibration_modality,
            "Run metadata calibration_modality mismatch",
        )
    return {"present": True, "path": str(metadata_path), "metadata": metadata}


def validate_atv_algorithm_metadata(
    pruned_model: Path,
    pruned_config: dict[str, Any],
    calibration_modality: str,
    expected_task: str,
    expected_samples: int,
    target_sparsity: float,
    sparsity_tolerance: float,
) -> dict[str, Any]:
    metadata_path = pruned_model / "qwen_atv_metadata.json"
    if not metadata_path.is_file():
        require(
            calibration_modality != "text",
            f"Missing ATV text-only algorithm metadata: {metadata_path}",
        )
        return {"present": False}

    metadata = read_json(metadata_path)
    require(metadata.get("algorithm") == "ATV-Pruning", "ATV metadata algorithm mismatch")
    require(
        metadata.get("calibration_modality") == calibration_modality,
        "ATV metadata calibration_modality mismatch",
    )
    require(metadata.get("task_name") == expected_task, "ATV metadata task mismatch")
    require(
        int(metadata.get("nsamples", -1)) == expected_samples,
        "ATV metadata sample count mismatch",
    )
    recorded_sparsity = float(metadata.get("sparsity_ratio", math.nan))
    require(
        math.isfinite(recorded_sparsity)
        and math.isclose(recorded_sparsity, target_sparsity, rel_tol=0.0, abs_tol=1e-12),
        "ATV metadata sparsity mismatch",
    )

    layer_statistics = metadata.get("layer_statistics")
    require(isinstance(layer_statistics, list), "ATV metadata layer_statistics must be a list")
    expected_layers = int(pruned_config.get("num_hidden_layers", 0))
    require(
        len(layer_statistics) == expected_layers,
        f"ATV metadata has {len(layer_statistics)} layer statistics; expected {expected_layers}",
    )

    achieved = metadata.get("achieved_llm_sparsity")
    if isinstance(achieved, dict) and "sparsity" in achieved:
        achieved_sparsity = float(achieved["sparsity"])
        require(
            math.isclose(
                achieved_sparsity,
                target_sparsity,
                rel_tol=0.0,
                abs_tol=sparsity_tolerance,
            ),
            "ATV metadata achieved_llm_sparsity does not match target",
        )

    if calibration_modality == "text":
        require(
            metadata.get("algorithm_variant") == "text-only zero-visual-token ablation",
            "ATV text-only metadata algorithm_variant mismatch",
        )
        require(
            metadata.get("official_multimodal_atv") is False,
            "ATV text-only metadata must mark official_multimodal_atv=false",
        )
        require(
            metadata.get("visual_token_selection") == "forced_zero",
            "ATV text-only metadata visual_token_selection mismatch",
        )
        require(
            metadata.get("alpha_effective") is False,
            "ATV text-only metadata must mark alpha_effective=false",
        )

        for expected_layer, layer in enumerate(layer_statistics):
            require(layer.get("layer") == expected_layer, "ATV text-only metadata layer index mismatch")
            require(
                layer.get("mode") == "text_only_zero_visual",
                f"ATV text-only layer {expected_layer} mode mismatch",
            )
            require(
                int(layer.get("sample_count", -1)) == expected_samples,
                f"ATV text-only layer {expected_layer} sample_count mismatch",
            )
            for field in ("text_tokens", "visual_tokens", "selected_visual_tokens", "padding_tokens"):
                require(
                    isinstance(layer.get(field), list)
                    and len(layer[field]) == expected_samples,
                    f"ATV text-only layer {expected_layer} field {field} has wrong length",
                )
            require(
                all(int(value) > 0 for value in layer["text_tokens"]),
                f"ATV text-only layer {expected_layer} contains empty text samples",
            )
            require(
                all(int(value) == 0 for value in layer["visual_tokens"]),
                f"ATV text-only layer {expected_layer} contains visual tokens",
            )
            require(
                all(int(value) == 0 for value in layer["selected_visual_tokens"]),
                f"ATV text-only layer {expected_layer} selected visual tokens",
            )
            require(
                int(layer.get("total_visual_tokens", -1)) == 0
                and int(layer.get("total_selected_visual_tokens", -1)) == 0,
                f"ATV text-only layer {expected_layer} visual totals are non-zero",
            )
            require(
                layer.get("visual_token_selection") == "forced_zero"
                and layer.get("alpha_effective") is False,
                f"ATV text-only layer {expected_layer} token-selection flags mismatch",
            )
    elif calibration_modality == "mixed_frozen":
        require(
            metadata.get("algorithm_variant")
            == (
                "paired same-image key-content restatement and answer-free "
                "understanding hint with frozen official selection"
            ),
            "ATV mixed-frozen metadata algorithm_variant mismatch",
        )
        require(
            metadata.get("official_multimodal_atv") is False,
            "ATV mixed-frozen metadata must distinguish the extension from "
            "the unmodified official run",
        )
        require(
            metadata.get("official_atv_weight_metric_and_pruning_order") is True,
            "ATV mixed-frozen metadata must preserve the official weight "
            "metric and sequential pruning order",
        )
        require(
            metadata.get("visual_token_selection")
            == "frozen_official_topk_cosine_distance",
            "ATV mixed-frozen metadata visual_token_selection mismatch",
        )
        require(
            metadata.get("alpha_effective") is False,
            "ATV mixed-frozen selection must not recompute alpha-dependent "
            "token counts",
        )
        require(
            metadata.get("text_stream_kind") == "same_image_hints",
            "ATV mixed-frozen text stream is not same-image hints",
        )
        require(
            int(metadata.get("text_nsamples", -1)) == expected_samples,
            "ATV mixed-frozen text sample count mismatch",
        )
        multimodal_weight = float(
            metadata.get("atv_multimodal_weight", math.nan)
        )
        text_weight = float(metadata.get("atv_text_weight", math.nan))
        require(
            math.isfinite(multimodal_weight)
            and math.isfinite(text_weight)
            and 0.0 < multimodal_weight < 1.0
            and math.isclose(
                multimodal_weight + text_weight,
                1.0,
                rel_tol=0.0,
                abs_tol=1e-12,
            ),
            "ATV mixed-frozen stream weights are invalid",
        )
        require(
            isinstance(metadata.get("selection_cache_context"), dict),
            "ATV mixed-frozen selection cache context is missing",
        )
        require(
            isinstance(metadata.get("atv_selection_cache_in"), str)
            and metadata["atv_selection_cache_in"],
            "ATV mixed-frozen selection cache source is missing",
        )
        selection_cache_path = Path(metadata["atv_selection_cache_in"])
        require(
            selection_cache_path.is_file(),
            f"ATV mixed-frozen selection cache does not exist: "
            f"{selection_cache_path}",
        )
        selection_cache = read_json(selection_cache_path)
        require(
            selection_cache.get("algorithm") == "ATV-Pruning"
            and selection_cache.get("selection_definition")
            == "official_multimodal_topk_cosine_distance",
            "ATV mixed-frozen selection cache is not an official multimodal "
            "ATV cache",
        )
        require(
            selection_cache.get("context")
            == metadata.get("selection_cache_context"),
            "ATV mixed-frozen selection cache context differs from the model "
            "metadata",
        )
        cached_layers = selection_cache.get("layers")
        require(
            isinstance(cached_layers, list)
            and len(cached_layers) == expected_layers,
            "ATV mixed-frozen selection cache layer count mismatch",
        )
        mixed_statistics = metadata.get("mixed_stream_statistics")
        require(
            isinstance(mixed_statistics, dict),
            "ATV mixed-frozen stream statistics are missing",
        )
        require(
            int(mixed_statistics.get("multimodal_samples", -1))
            == expected_samples
            and int(mixed_statistics.get("text_samples", -1))
            == expected_samples,
            "ATV mixed-frozen stream sample counts mismatch",
        )
        require(
            mixed_statistics.get("visual_selection")
            == "frozen from paired official ATV cache",
            "ATV mixed-frozen stream did not report frozen official selection",
        )

        for expected_layer, layer in enumerate(layer_statistics):
            cached_layer = cached_layers[expected_layer]
            require(
                cached_layer.get("layer") == expected_layer,
                "ATV mixed-frozen cached layer index mismatch",
            )
            cached_indices = cached_layer.get("indices")
            require(
                isinstance(cached_indices, list)
                and len(cached_indices) == expected_samples,
                f"ATV mixed-frozen cached layer {expected_layer} sample count "
                "mismatch",
            )
            for sample_index, values in enumerate(cached_indices):
                require(
                    isinstance(values, list)
                    and all(isinstance(value, int) for value in values)
                    and values == sorted(set(values)),
                    f"ATV mixed-frozen cached layer {expected_layer}, sample "
                    f"{sample_index} has invalid indices",
                )
            require(
                layer.get("layer") == expected_layer,
                "ATV mixed-frozen metadata layer index mismatch",
            )
            require(
                layer.get("mode")
                == "mixed_multimodal_plus_text_frozen_selection",
                f"ATV mixed-frozen layer {expected_layer} mode mismatch",
            )
            require(
                int(layer.get("sample_count", -1)) == expected_samples,
                f"ATV mixed-frozen layer {expected_layer} multimodal sample "
                "count mismatch",
            )
            require(
                int(layer.get("text_stream_sample_count", -1))
                == expected_samples,
                f"ATV mixed-frozen layer {expected_layer} text sample count "
                "mismatch",
            )
            for field in (
                "text_tokens",
                "visual_tokens",
                "selected_visual_tokens",
            ):
                require(
                    isinstance(layer.get(field), list)
                    and len(layer[field]) == expected_samples,
                    f"ATV mixed-frozen layer {expected_layer} field {field} "
                    "has wrong length",
                )
            require(
                all(int(value) > 0 for value in layer["text_tokens"]),
                f"ATV mixed-frozen layer {expected_layer} contains an empty "
                "multimodal text stream",
            )
            require(
                all(int(value) > 0 for value in layer["visual_tokens"]),
                f"ATV mixed-frozen layer {expected_layer} contains a sample "
                "without visual tokens",
            )
            require(
                all(
                    0 <= int(selected) <= int(available)
                    for selected, available in zip(
                        layer["selected_visual_tokens"],
                        layer["visual_tokens"],
                    )
                ),
                f"ATV mixed-frozen layer {expected_layer} has invalid frozen "
                "visual-token counts",
            )
            require(
                layer["selected_visual_tokens"]
                == [len(values) for values in cached_indices],
                f"ATV mixed-frozen layer {expected_layer} selected-token "
                "counts differ from the paired official cache",
            )
            require(
                layer["visual_tokens"] == cached_layer.get("visual_tokens")
                and layer["text_tokens"] == cached_layer.get("text_tokens"),
                f"ATV mixed-frozen layer {expected_layer} token counts differ "
                "from the paired official cache",
            )
            require(
                int(layer.get("text_stream_total_text_tokens", 0)) > 0,
                f"ATV mixed-frozen layer {expected_layer} has no added text "
                "statistics",
            )
            require(
                layer.get("visual_token_selection")
                == "frozen_official_topk_cosine_distance"
                and layer.get("alpha_effective") is False,
                f"ATV mixed-frozen layer {expected_layer} frozen-selection "
                "flags mismatch",
            )
            require(
                math.isclose(
                    float(layer.get("multimodal_weight", math.nan)),
                    multimodal_weight,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
                and math.isclose(
                    float(layer.get("text_weight", math.nan)),
                    text_weight,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ),
                f"ATV mixed-frozen layer {expected_layer} stream weights "
                "mismatch",
            )
    else:
        require(
            metadata.get("visual_token_selection") in (None, "topk_cosine_distance"),
            "ATV multimodal metadata visual_token_selection mismatch",
        )

    return {"present": True, "path": str(metadata_path), "metadata": metadata}


def validate_tamp_algorithm_metadata(
    pruned_model: Path,
    pruned_config: dict[str, Any],
    calibration_modality: str,
    expected_task: str,
    expected_samples: int,
    target_sparsity: float,
    sparsity_tolerance: float,
) -> dict[str, Any]:
    metadata_path = pruned_model / "qwen_tamp_metadata.json"
    if not metadata_path.is_file():
        require(
            calibration_modality != "text",
            f"Missing TAMP text-only algorithm metadata: {metadata_path}",
        )
        return {"present": False}

    metadata = read_json(metadata_path)
    require(metadata.get("algorithm") == "TAMP", "TAMP metadata algorithm mismatch")
    require(
        metadata.get("calibration_modality") == calibration_modality,
        "TAMP metadata calibration_modality mismatch",
    )
    require(metadata.get("task_name") == expected_task, "TAMP metadata task mismatch")
    require(
        int(metadata.get("nsamples", -1)) == expected_samples,
        "TAMP metadata sample count mismatch",
    )
    recorded_sparsity = float(metadata.get("sparsity_ratio", math.nan))
    require(
        math.isfinite(recorded_sparsity)
        and math.isclose(recorded_sparsity, target_sparsity, rel_tol=0.0, abs_tol=1e-12),
        "TAMP metadata sparsity mismatch",
    )
    require(metadata.get("token_selection") == "amia", "TAMP must use AMIA token selection")
    require(metadata.get("score_method") == "density_sum", "TAMP must use density_sum DAS")
    require(
        metadata.get("sparsity_ratio_granularity") == "layer",
        "TAMP must use layer-wise DAS sparsity",
    )

    expected_layers = int(pruned_config.get("num_hidden_layers", 0))
    expected_linear_count = expected_layers * 7
    layer_sparsity = metadata.get("layer_sparsity")
    require(isinstance(layer_sparsity, dict), "TAMP metadata layer_sparsity must be a dict")
    require(
        len(layer_sparsity) == expected_linear_count,
        f"TAMP layer_sparsity has {len(layer_sparsity)} entries; expected {expected_linear_count}",
    )
    max_sparsity = float(metadata.get("max_sparsity_per_layer", math.nan))
    require(
        math.isfinite(max_sparsity)
        and target_sparsity <= max_sparsity <= 1,
        "TAMP metadata max_sparsity_per_layer is invalid",
    )
    require(
        all(0 <= float(value) <= max_sparsity + 1e-12 for value in layer_sparsity.values()),
        "TAMP layer_sparsity violates max_sparsity_per_layer",
    )

    density_statistics = metadata.get("density_statistics")
    require(
        isinstance(density_statistics, list),
        "TAMP metadata density_statistics must be a list",
    )
    require(
        len(density_statistics) == expected_linear_count,
        f"TAMP density_statistics has {len(density_statistics)} entries; expected {expected_linear_count}",
    )
    allocation = metadata.get("allocation_statistics")
    require(isinstance(allocation, dict), "TAMP metadata allocation_statistics must be a dict")
    require(
        int(allocation.get("group_count", -1)) == expected_linear_count,
        "TAMP allocation group_count mismatch",
    )
    require(
        int(allocation.get("target_keep_parameters", -1))
        == int(allocation.get("allocated_keep_parameters", -2)),
        "TAMP allocation did not preserve exact keep budget",
    )

    achieved = metadata.get("achieved_llm_sparsity")
    if isinstance(achieved, dict) and "sparsity" in achieved:
        achieved_sparsity = float(achieved["sparsity"])
        require(
            math.isclose(
                achieved_sparsity,
                target_sparsity,
                rel_tol=0.0,
                abs_tol=sparsity_tolerance,
            ),
            "TAMP metadata achieved_llm_sparsity does not match target",
        )

    if calibration_modality == "text":
        require(
            metadata.get("algorithm_variant") == "single-modality text reduction",
            "TAMP text-only metadata algorithm_variant mismatch",
        )
        require(
            metadata.get("official_multimodal_tamp") is False,
            "TAMP text-only metadata must mark official_multimodal_tamp=false",
        )
        require(
            metadata.get("text_das_definition") == "s = s_l",
            "TAMP text-only metadata text_das_definition mismatch",
        )
        require(
            metadata.get("text_das_importance") == "3 * (1 - s_l)",
            "TAMP text-only metadata text_das_importance mismatch",
        )
        for item in density_statistics:
            require(
                item.get("defined_terms") == ["l"],
                f"TAMP text-only DAS should define only language term: {item.get('name')}",
            )
            require(
                int(item.get("v_count", -1)) == 0
                and int(item.get("vl_count", -1)) == 0,
                f"TAMP text-only DAS saw visual/cross terms: {item.get('name')}",
            )
            require(
                int(item.get("l_count", -1)) == expected_samples
                and int(item.get("sample_count", -1)) == expected_samples,
                f"TAMP text-only DAS sample count mismatch: {item.get('name')}",
            )
            require(
                math.isfinite(float(item.get("das_score", math.nan)))
                and float(item.get("das_score", -1)) >= 0,
                f"TAMP text-only DAS score is invalid: {item.get('name')}",
            )
    else:
        require(
            metadata.get("official_multimodal_tamp") in (None, True),
            "TAMP multimodal metadata official_multimodal_tamp mismatch",
        )

    return {"present": True, "path": str(metadata_path), "metadata": metadata}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--pruned-model", type=Path, required=True)
    parser.add_argument("--method", choices=("atv", "tamp"), required=True)
    parser.add_argument(
        "--calibration-modality",
        choices=("multimodal", "text", "mixed_frozen"),
        default="multimodal",
    )
    parser.add_argument("--expected-task", required=True)
    parser.add_argument("--expected-samples", type=int, required=True)
    parser.add_argument("--target-sparsity", type=float, default=0.5)
    parser.add_argument("--sparsity-tolerance", type=float, default=5e-4)
    parser.add_argument("--require-run-metadata", action="store_true")
    args = parser.parse_args()

    for model_dir in (args.base_model, args.pruned_model):
        require_model_files(model_dir)

    base_config = read_json(args.base_model / "config.json")
    pruned_config = read_json(args.pruned_model / "config.json")
    for config, label in ((base_config, "base"), (pruned_config, "pruned")):
        require(
            str(config.get("model_type", "")).startswith("qwen2"),
            f"{label} model is not Qwen2-VL: {config.get('model_type')!r}",
        )
        require(
            int(config.get("num_hidden_layers", 0)) == 28,
            f"{label} model has unexpected layer count: {config.get('num_hidden_layers')}",
        )

    base_map = read_weight_map(args.base_model)
    pruned_map = read_weight_map(args.pruned_model)

    metadata = check_run_metadata(
        args.pruned_model,
        args.method,
        args.expected_task,
        args.expected_samples,
        args.target_sparsity,
        args.calibration_modality,
        args.require_run_metadata,
    )
    atv_metadata = None
    tamp_metadata = None
    if args.method == "atv":
        atv_metadata = validate_atv_algorithm_metadata(
            args.pruned_model,
            pruned_config,
            args.calibration_modality,
            args.expected_task,
            args.expected_samples,
            args.target_sparsity,
            args.sparsity_tolerance,
        )
    if args.method == "tamp":
        tamp_metadata = validate_tamp_algorithm_metadata(
            args.pruned_model,
            pruned_config,
            args.calibration_modality,
            args.expected_task,
            args.expected_samples,
            args.target_sparsity,
            args.sparsity_tolerance,
        )
    sparsity = compute_llm_sparsity(args.pruned_model, pruned_map)
    require(
        math.isclose(
            sparsity["sparsity"],
            args.target_sparsity,
            rel_tol=0.0,
            abs_tol=args.sparsity_tolerance,
        ),
        f"LLM sparsity {sparsity['sparsity']:.8f} != target {args.target_sparsity}",
    )

    summary = {
        "method": args.method,
        "task": args.expected_task,
        "calibration_modality": args.calibration_modality,
        "samples": args.expected_samples,
        "target_sparsity": args.target_sparsity,
        "metadata": metadata,
        "atv_algorithm_metadata": atv_metadata,
        "tamp_algorithm_metadata": tamp_metadata,
        "llm_projection_sparsity": sparsity,
        "visual": compare_visual_tensors(args.base_model, args.pruned_model, base_map, pruned_map),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Qwen2-VL pruned-model validation: READY FOR EVAL")


if __name__ == "__main__":
    main()
